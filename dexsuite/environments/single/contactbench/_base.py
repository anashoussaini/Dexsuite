"""ContactBench 1.0 tasks in DexSuite: the shared base.

Names.  Every task is registered as ``cb_<task>`` (its default variant) and takes its variant in the name, never as
a keyword: ``ds.make("cb_turn_door_handle-handle2-s10-u72", ...)``.  A variant is a list of tokens joined by ``-``,
one per variation axis, in any order; an axis left out takes its default.  The tokens of the kit's objects are the
asset tokens of ``docs/contactbench.md`` (``s10`` = the 10 mm return spring, ``u72`` = 72 deg to unlock, ...);
a task's own axes (which charging block, the dial's target) have word tokens listed in the task's docstring.
``env.task_name`` is the canonical name (every axis, in the task's order).

Physics.  The kit's mechanisms were checked in Genesis 0.4.3 at dt 1-2 ms with the GJK collider, joint limits on and
a constraint time constant of 2 dt (``scripts/assets/contactbench/probes.py``); the tasks run with the same settings,
at a 2 ms step with a 4 ms time constant.  Mechanism terms that MJCF cannot hold (a return spring's preload, a
thread's load-dependent friction) are applied around every physics step by the base.  The scenes with the kit's
keyring (``cb_grasp_target_key_from_keychain``, ``cb_unlock_and_open_door`` and ``cb_hang_object-keychain``) split
each step into two 1 ms substeps with the same time constant (``KEYRING_SUBSTEPS``), because at 2 ms a part can
pass through the ring's thin band, which no real part can do.
On the kit's 2.5 mm band, a keychain of four parts hanging still and dropped onto the table kept every part at up
to 0.55 m/s (a 15 mm drop) and lost one at 0.71 m/s (25 mm); at 1 ms it kept every part up to 1.59 m/s (130 mm)
and lost the first at 2.16 m/s (240 mm).  These scenes take about 1.25 times as long to run.  The split ring of
``cb_add_keys_to_keyring`` (a 0.8 mm flat wire, ``AddKeysToKeyring.split_ring``) stays at 2 ms: with 64-bit floats
(``Sim.precision``) it kept a key hung on it and thrown down, along its axis or across it at up to 2.5 m/s there,
and at 1 ms with the same time constant it let one through from 1.0 m/s; with 32-bit floats at 2 ms, 2 of 40 such
throws went through (0.71 m/s down, 1.0 m/s across).  ``Sim.physics_substeps`` overrides the task's value.

Gripper.  The UMI's fingertip pads are elastomer, and every task gives them the same contact model:

* Their collision geoms get a contact time constant of ``PAD_TIMECONST`` (10 ms; the kit's printed parts keep
  2 dt = 4 ms, and a contact averages the two).  With the kit's stiff value on the pads, a pad pressing a sprung lever
  settled to a few um of penetration, Genesis's GJK lost the contact for single steps, and the spring-loaded finger
  and lever met again at up to 0.8 m/s: one-step wrist-force spikes of 35-48 N over a running median of 15 N on the
  door handle's 10 mm spring.  A softer pad creeps under rotation instead: a pinched tool, touching nothing else,
  slid along the pads 0.6, 1.5 and 3.0 mm per 360 deg of wrist yaw at 4, 10 and 20 ms, whatever the squeeze.
  10 ms keeps the door handle's peaks at 28-29 N (24 N at 20 ms) with half the creep of 20 ms.
* The finger frames the pads sit on get the same time constant: their convex hulls fill the pads' pockets and reach
  within 0.2 mm of the pad faces, so a part pressed into a pad met the hull's stiff edge and the load jumped between
  the two for single steps (at 20 ms, 30-36 N on the 10 mm spring; 20-24 N with the frames as compliant as the pads).
* Their friction is ``PAD_MU`` = 1.4 (ContactBench's rubberized pads).  A soft contact under a sustained tangential
  load creeps: a pinch at 80 % of its Coulomb capacity let a 10 mm spring wind a 50 mm doorknob back 10-25 deg.
  ContactBench raises MuJoCo's impratio to 10 for grasps (its suite's grasp setting); Genesis 0.4.3 has no impratio,
  and its no-slip pass (``NOSLIP_ITERATIONS``) does the same job.  That pass keeps each friction pyramid pair's share
  of the normal force, so a pinch holds about 0.6 mu N along a single tangent (26.0 N on 31.9 N measured at the slip).
  The pass acts on every contact, not only the pads', and it locks parts dropped into a wedge: three nested cups
  (0.149 N each) set 0.1 mm above their rest pose fell into each other and pressed with about 20 N, and lifting the
  top cup lifted all three; set at their rest pose they pressed with about 2 N and came apart.  So a reset sets nested
  and stacked parts at their rest poses instead of dropping them.  A pinch needs the pass: without it a 2.7 N rim
  pinch on a cup slipped 1.4 mm in a 150 mm carry and dropped the cup 3 s into the hold.
* Their contacts have torsional friction, ``PAD_TORSION_MU`` = 5 mm (:class:`PadTorsion`): for each pad and each link
  it touches, the torque about the contact normal is at most 5 mm times the pair's normal force; below that the pad
  sticks, at it the part slips, and the link and the pad get equal and opposite torques.  Genesis 0.4.3 contacts have
  none (MuJoCo's condim 4).  ContactBench turns MuJoCo's on at mu_torsional 0.005 m, about the patch radius: without
  it a fork twisted 100+ deg out of a 6 N/pad pinch and a cap did not follow the wrist (force_bench ``rig.py``).  Here
  a part pinched at one point per pad turned freely about the pinch axis: bulb 2, pinched at its equator with its
  centre of mass 2.2-4.5 mm above the pinch line, tipped 42 deg in 0.3 s at 6 N per pad, and bulbs and caps pivoted
  1.5 deg in the pinch while the thread start allows 0.75 deg.  With it, bulb 2 turns at most 0.38 deg below 0.9 of
  the limit and slips at 1.00-1.02 of it.  The torque is applied before each physics step from the last one's
  contacts, so the stick is a spring-damper scaled to the part's inertia I about the normal (deadbeat for a part
  between both pads) and only as stiff as I allows: a torque T twists a pinched part T dt^2 / I, 0.008 deg per mN m
  for bulb 2 and 1 deg per mN m for key 1 (1.4 g).  Flat parts are held by their contact patch as well (key 1 has
  about 160 contacts per pinch and did not slip at 1.6 times the limit).  The spring would keep its torque against
  that patch once the outside load is gone (the wrench kept 27.5 mN m, 92 % of the limit, for 40 s after the table let
  go of its jaw), where MuJoCo's torsional friction, solved at the velocity level, keeps none; so the stick lets go of
  what the pads' own contacts have held against it for 50 ms, down to 2 % of the limit, on a free part that touches
  nothing but the gripper (key 1 wound to 0.8 of the limit: 15.4 to 0.36 mN m in the 10 physics steps after the 50 ms,
  the key still; the wrench: 0.7 mN m 0.45 s after the table let go and under 0.1 mN m from 1 s, its patch carrying
  the 0.3-1.5 mN m of gravity).  While anything else touches or holds the part the spring keeps its torque, as the
  release cannot tell the pads' share of that load from a wind-up: on their sockets, letting go tilted bulbs 2 and 3
  off their thread starts.  The hook costs about 0.1 ms per physics step (125.6 against 123.1 ms per control step,
  bulb 2 held); the release adds 0.01 ms, and 0.07-0.09 ms on the steps where it checks a free part and computes the
  pads' moment (bulb 2 and key 1 held, on a loaded node).

Success.  ContactBench states each task's success criterion in words (the paper's Table C1) and its simulation
splits it into checks.  A task here defines the same checks in :meth:`ContactBenchEnv._criteria`; ``info["criteria"]``
reports each one and success is all of them.  The paper's other metrics are in ``info`` too: ``progress`` (the task's
stages reached, 0 to 1) and ``peak_wrist_force_N`` (the paper counts episodes above 40 N).  That peak is the
largest net contact force on the gripper averaged over ``WRIST_FORCE_WINDOW_S`` = 10 ms, as a wrist force/torque
sensor of about 100 Hz bandwidth reads it.  Per physics step the force has single 2 ms spikes where GJK loses a
contact and finds it again: 38-76 N on one pad between steps of 0.3-20 N, plugging USB sticks 2 and 3 in.  The
raw per-step peak is ``peak_wrist_force_raw_N``.

A simulation that blows up ends its episode as a failure, and only its own.  Genesis flags an env whose constraint
forces or accelerations turned non-finite and raises at the start of a later step, which ends every env of the
batch (C04's knife, dropped onto a bin wall, spun up to 180-250 rad/s and gained energy in free flight until the
solver failed).  After every physics step the base puts a flagged env back to the scene's initial state; the
control step ends its episode as a failure with ``info["sim_unstable"]``, the usual reset follows, and the other
envs run on.  Steps without a flag are unchanged.
"""

from __future__ import annotations

import functools
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import genesis as gs
import numpy as np
import torch

from dexsuite.core.registry import register_env
from dexsuite.environments.base_env import BaseEnv
from dexsuite.utils import contactbench as cb

TABLE_Z = -0.006          # DexSuite's table top (the arena puts the vention table's top just below z = 0)
SIM_DT = 0.002            # the kit's mechanisms are checked at 1-2 ms
KEYRING_SUBSTEPS = 2      # physics substeps per SIM_DT in the scenes with the kit's keyring (module docstring)
WRIST_FORCE_LIMIT_N = 40.0  # the paper's "peak wrist force exceeding 40 N"
WRIST_FORCE_WINDOW_S = 0.010  # the wrist force is averaged over this before its peak is taken (module docstring)
# the pads' torsional friction (module docstring, "Gripper."; PadTorsion)
PAD_TORSION_MU = 0.005    # m: a pad's torque about the contact normal is at most this times its normal force
                          # (ContactBench, force_bench rig.py: MuJoCo condim 4 at mu_torsional 0.005 m, "about the
                          # contact patch radius", 5 mm on its 17.5 mm pad)
PAD_TORSION_ALPHA = 0.5   # the stick's spring k = ALPHA I / dt^2 and damper c = BETA I / dt per pad, I the touched
PAD_TORSION_BETA = 0.5    # link's inertia about the normal: deadbeat for a part pinched by both pads (PadTorsion)
PAD_TORSION_I_MAX = 1e-4  # kg m^2: I at most (a fixed link, a heavy part), k <= 12.5 N m/rad per pad
PAD_TORSION_RELEASE = 0.5   # per physics step: the share of the pads' own contact moment against the stick's
                            # spring that comes off the spring (PadTorsion: no torque kept against the pads)
PAD_TORSION_DEADBAND = 0.02  # of mu N: an opposing contact moment up to this is left alone (contact noise)
PAD_TORSION_HOLD = 0.05      # s: the pads' contacts hold against the spring this long, every physics step, before
                             # the release (a part's other contact lost for a step or two does not count)


# ── names ────────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Axis:
    """One variation axis of a task: ContactBench's variation name, its tokens and the default token.

    ``values`` maps each token to what the task uses (an asset variant token, a number, a part name)."""

    name: str
    values: dict[str, Any]
    default: str
    labels: dict[str, str] = field(default_factory=dict)  # token -> ContactBench's website label

    def __post_init__(self):
        if self.default not in self.values:
            raise ValueError(f"axis {self.name!r}: default {self.default!r} is not one of {list(self.values)}")


def parse_variant(axes: tuple[Axis, ...], variant: str, task: str = "") -> dict[str, str]:
    """{axis name: token} for a variant string (tokens in any order, axes left out take their default)."""
    out: dict[str, str] = {}
    for tok in (t for t in variant.lower().split("-") if t):
        hits = [a for a in axes if tok in a.values]
        if not hits:
            valid = "; ".join(f"{a.name}: {' '.join(a.values)}" for a in axes) or "none (this task has no variants)"
            raise ValueError(f"cb_{task}: unknown variant token {tok!r}. Tokens: {valid}")
        a = hits[0]
        if a.name in out:
            raise ValueError(f"cb_{task}: two values for {a.name!r}: {out[a.name]!r} and {tok!r}")
        out[a.name] = tok
    for a in axes:
        out.setdefault(a.name, a.default)
    return out


def canonical_name(task: str, axes: tuple[Axis, ...], chosen: dict[str, str]) -> str:
    toks = [chosen[a.name] for a in axes]
    return "-".join([f"cb_{task}", *toks])


def register_cb_task(cls):
    """Register a ContactBench task class as ``cb_<cls.TASK>`` (its variants resolve through ``ds.make``)."""
    if not cls.TASK:
        raise ValueError(f"{cls.__name__} has no TASK")
    return register_env(f"cb_{cls.TASK}")(cls)


# ── fixtures: one movable root per file ─────────────────────────────────────────────────────────────────────────
_CACHE = Path(os.environ.get("DEXSUITE_CB_CACHE", Path(tempfile.gettempdir()) / f"dexsuite_cb_{os.getuid()}"))


@functools.lru_cache(maxsize=None)
def rooted_file(path: str) -> str:
    """The MJCF at ``path`` with all its top-level bodies under one body ``fixture_root``.

    Genesis moves an entity by its base link; bodies that are children of ``worldbody`` in the file (a dial's knob,
    a door's leaf) do not follow ``set_pos`` after the build.  Under one root they do, so a fixture can be placed per
    episode.  Files with a single top-level body are returned unchanged."""
    src = Path(path).resolve()
    root = ET.parse(src).getroot()
    wb = root.find("worldbody")
    tops = wb.findall("body")
    if len(tops) <= 1:
        return str(src)
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    for key in ("meshdir", "texturedir"):
        if comp.get(key) is not None or key == "meshdir":
            comp.set(key, str((src.parent / comp.get(key, "")).resolve()))
    wrap = ET.Element("body", {"name": "fixture_root", "pos": "0 0 0"})
    for b in tops:
        wb.remove(b)
        wrap.append(b)
    wb.append(wrap)
    out = _CACHE / src.parent.name / src.name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    ET.ElementTree(root).write(tmp)
    os.replace(tmp, out)
    return str(out)


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


@dataclass
class Part:
    """A kit object in a task's scene."""

    v: Any                      # cb.Variant or cb.Installed
    entity: Any
    fixed: bool
    role: str | None = None
    z_lo: float = 0.0           # lowest point below the base origin at qpos 0 (m, filled after build)
    hooks: list = field(default_factory=list)


# ── the pads' torsional friction ────────────────────────────────────────────────────────────────────────────────
def _qmat(q) -> np.ndarray:
    """(3, 3) rotation matrix of a unit quaternion (w, x, y, z)."""
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _np(t) -> np.ndarray:
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


class PadTorsion:
    """Torsional friction of the gripper's pads, applied before every physics step (module docstring, "Gripper.").

    For each pad and each link it touches (the robot's own links aside), the torque about the pair's contact normal
    n (its contacts' normals weighted by their normal forces, from the pad into the link) is at most ``mu N``, N the
    pair's total normal force in the last physics step.  Below that the pair sticks: a spring and a damper on the
    relative spin w = (w_link - w_pad) . n, tau = -(k phi + c w), the anchor phi integrating w.  At the limit it
    slips, and phi is reset so that the spring alone sits at the limit.  A pair with no contact in a step forgets its
    anchor.  tau n goes to the link and -tau n to the pad.  Genesis clears external torques at the end of every
    ``scene.step()``, so :meth:`pre_step` applies them for the next step only.

    The spring is the stick's memory: it holds a sustained load (gravity on a part pinched at one point per pad,
    which Genesis's contacts cannot hold about n) with the torque the part needed in the last steps.  The pads' own
    contacts hold torque about n as well (a flat part's patch, a round part touched at two points), so once the
    outside load is gone they would hold the spring's torque for good.  MuJoCo's torsional friction is solved at the
    velocity level and keeps none.  So before each step, on a free part (its entity's only link, on a free joint)
    that touches nothing but the gripper, where the pads' contacts' moment (about the part's centre of pressure on
    the pads: each pad's patch and the couple of the two pads' friction forces) has opposed the springs' torque by
    more than ``deadband`` x mu N in every physics step of the last ``hold`` seconds, ``release`` of that excess
    comes off the springs (their anchors scaled down together): the springs keep what the load needs and leave the
    rest to the contacts.  The release cannot tell the pads' contacts holding a wind-up from their share of another
    load, so it waits for that load to be gone.  Bulbs on their sockets showed both: bulb 2's contact with its
    socket dropped out for one or two physics steps at a time (the hold covers that), and bulb 3's pads held the
    springs' torque against the socket's push for longer than the hold; letting go in either left the bulb tilted
    1.0-1.4 deg in the socket (0.05-0.7 deg kept) and its thread never caught.  A wind-up on a part held by
    something else (a socket, a thread, a hinge, the table) stays, as an elastic pad's would, until the part turns,
    the pads open or the part hangs from the gripper alone.

    The torque is explicit (from the state at the start of the step), so k and c scale with the link's inertia about
    n, I = 1 / (n . I_link^-1 n) (the least it can have about n: joints and other contacts only add to it), at most
    ``i_max``: k = alpha I / dt^2, c = beta I / dt.  A part pinched by both pads gets both pairs' torques, a spring-
    damper of a = 2 alpha, b = 2 beta in those units: the update is stable for a + 2 b < 4 and b < 2, and deadbeat
    (the twist settled in one step, the spin stopped in the next) at a = b = 1.  The price is the stick's stiffness,
    2 alpha I / dt^2: a steady torque T twists a pinched part by T dt^2 / (2 alpha I).  The release only scales the
    stored torque down: by 1 - release per step against contacts that hold the part, to deadband x mu N.

        hook = PadTorsion(env)
        hook.reset(envs_idx)                            # with every reset
        hook.pre_step(); scene.step(); hook.post_step()

    ``last``: the pairs of the last :meth:`pre_step` (env, pad, link, normal, N, omega, phi, tau, slip, I and
    M_pad, the pads' contacts' moment on the link about n in the last step, NaN where the release did not look:
    springs within the deadband, a part that is not free or touches something else), one entry per pair."""

    def __init__(self, env, mu: float = PAD_TORSION_MU, alpha: float = PAD_TORSION_ALPHA,
                 beta: float = PAD_TORSION_BETA, i_max: float = PAD_TORSION_I_MAX,
                 release: float = PAD_TORSION_RELEASE, deadband: float = PAD_TORSION_DEADBAND,
                 hold: float = PAD_TORSION_HOLD):
        solver = env.scene.sim.rigid_solver
        hand = env.robot.hand_ent
        self.solver, self.collider = solver, solver.collider
        self.mu, self.alpha, self.beta, self.i_max = float(mu), float(alpha), float(beta), float(i_max)
        self.release, self.deadband, self.hold = float(release), float(deadband), float(hold)
        self.dt = float(env.scene.dt)
        self.batched = solver.n_envs > 0
        self.B, self.L = max(1, solver.n_envs), int(solver.n_links)
        self.pads = np.array([hand.get_link(n).idx for n in env.robot.gripper.tactile_links], dtype=np.int64)
        P, L = len(self.pads), self.L
        # by global link index, with a last slot for "no link" (-1)
        self.pad_of = np.full(L + 1, -1, dtype=np.int64)
        self.pad_of[self.pads] = np.arange(P)
        self.robot = np.zeros(L + 1, dtype=bool)
        self.robot[-1] = True
        for ent in (getattr(env.robot, "arm_ent", None), hand):
            if ent is not None:
                self.robot[ent.link_start:ent.link_end] = True
        # the free parts (the release's gate): a link that is its entity's only link, on a free joint
        self.free_part = np.zeros(L + 1, dtype=bool)
        for link in solver.links:
            joints = list(link.joints)
            if link.entity.n_links == 1 and joints and all(int(j.type) == int(gs.JOINT_TYPE.FREE) for j in joints):
                self.free_part[link.idx] = True
        # each link's inverse inertia about its centre of mass, in the link's frame (zero for a fixed or massless
        # link: I = i_max)
        self.iinv = np.zeros((L, 3, 3))
        for link in solver.links:
            try:
                inertia = np.asarray(link.inertial_i, dtype=float).reshape(3, 3)
                ok = not link.is_fixed and float(link.inertial_mass or 0.0) > 0.0 and np.linalg.det(inertia) > 0.0
            except (TypeError, ValueError):
                ok = False
            if ok:
                Ri = _qmat(link.inertial_quat)
                self.iinv[link.idx] = Ri @ np.linalg.inv(inertia) @ Ri.T
        self._pads = self.pads.tolist()
        self._iinv = self.iinv.tolist()
        self.anchors: dict[int, float] = {}            # pair key (its index in (B, pads, links)) -> phi (rad)
        self._held: dict[tuple, int] = {}               # (env, link) -> physics steps the pads' contacts have held
                                                        # against its springs (the release's hold)
        self.fresh = np.ones(self.B, dtype=bool)        # reset since the last physics step: its contacts are stale
        self._last: list = []
        # on the CPU with zero-copy fields: numpy views of the solver's contacts (collider.get_contacts slices the
        # same views), links' spins and orientations (as get_links_ang / get_links_quat read them) and applied
        # torques (RigidSolver.clear_external_force zeroes the same view), so a step costs no copy and no kernel
        self.fast = bool(gs.use_zerocopy) and gs.backend == gs.cpu and hasattr(self.collider, "_contact_data")
        if self.fast:
            from genesis.utils.misc import qd_to_torch

            d, ls = self.collider._contact_data, solver.links_state
            self._contact = [d[k].numpy() for k in ("link_a", "link_b", "normal", "force", "position")]  # (B, max, ...)
            self._n_contacts = qd_to_torch(self.collider._collider_state.n_contacts, copy=False).numpy()
            self._ang = qd_to_torch(ls.cd_ang, copy=False).numpy()                           # (L, B, 3)
            self._quat = qd_to_torch(ls.quat, copy=False).numpy()                            # (L, B, 4)
            self._applied = qd_to_torch(ls.cfrc_applied_ang, copy=False).numpy()             # (L, B, 3)

    def reset(self, envs_idx=None) -> None:
        idx = range(self.B) if envs_idx is None else np.asarray(envs_idx, dtype=np.int64).reshape(-1).tolist()
        self.fresh[list(idx)] = True
        gone, per_env = set(idx), len(self.pads) * self.L
        self.anchors = {k: v for k, v in self.anchors.items() if k // per_env not in gone}
        self._held = {k: v for k, v in self._held.items() if k[0] not in gone}

    @property
    def last(self) -> dict[str, np.ndarray]:
        """The pairs of the last :meth:`pre_step` (empty if none): env, pad, link, normal, N, omega, phi, tau, slip,
        I and M_pad, one entry per pair."""
        if not self._last:
            return {}
        cols = list(zip(*self._last))
        names = ("env", "pad", "link", "normal", "N", "omega", "phi", "tau", "slip", "I", "M_pad")
        return {k: np.asarray(v) for k, v in zip(names, cols)}

    def _contacts(self):
        """The last physics step's contacts touching a pad, flattened over (B, C): env, pad, the link touched, the
        normal from the pad into the link, the normal force, the contact point and the pad's force on the link, or
        None."""
        if self.fast:
            n = self._n_contacts.reshape(-1)
            C = int(n.max())
            if C == 0:
                return None
            la, lb, nrm, frc, pos = (a[:, :C] for a in self._contact)
        else:
            from genesis.utils.misc import qd_to_torch

            n = _np(qd_to_torch(self.collider._collider_state.n_contacts)).reshape(-1)
            if int(n.max()) == 0:
                return None
            c = self.collider.get_contacts(as_tensor=True, to_torch=True)
            la, lb, nrm, frc, pos = (_np(c[k]) for k in ("link_a", "link_b", "normal", "force", "position"))
            if not self.batched:
                la, lb, nrm, frc, pos = la[None], lb[None], nrm[None], frc[None], pos[None]
            C = la.shape[1]
        if self.B == 1:
            if self.fresh[0]:
                return None
            m = int(n[0])
            la, lb, nrm, frc, pos = la[0, :m], lb[0, :m], nrm[0], frc[0], pos[0]
        else:
            # a row past an env's contact count is left over from an earlier step
            valid = ((np.arange(C)[None, :] < n[:, None]) & ~self.fresh[:, None]).reshape(-1)
            la, lb = np.where(valid, la.reshape(-1), -1), np.where(valid, lb.reshape(-1), -1)
            nrm, frc, pos = nrm.reshape(-1, 3), frc.reshape(-1, 3), pos.reshape(-1, 3)
        self._ab = (la, lb, C)                              # every contact's links, for the release's gate
        pa, pb = self.pad_of[la], self.pad_of[lb]
        pad_b = pb >= 0                                     # the pad is the contact's geom B, else geom A
        pad, other = np.where(pad_b, pb, pa), np.where(pad_b, la, lb)
        hit = np.flatnonzero((pad >= 0) & ~self.robot[other])
        if not hit.size:
            return None
        # Genesis: the normal points from geom B to geom A, the force on B is -N normal plus the friction
        sign = np.where(pad_b[hit], 1.0, -1.0)[:, None]
        nrm_h, frc_h = nrm[hit].astype(np.float64), frc[hit].astype(np.float64)
        N = np.maximum(-(frc_h * nrm_h).sum(-1), 0.0)
        # the normal from the pad into the link, and the pad's force on the link (on geom A, minus the force)
        return (hit // C, pad[hit], other[hit].astype(np.int64), nrm_h * sign, N, pos[hit].astype(np.float64),
                -frc_h * sign)

    def pre_step(self) -> None:
        """Apply the pads' torsional friction for the next physics step (from the last step's contacts)."""
        self._last = []
        got = self._contacts()
        if got is None:
            self.anchors, self._held = {}, {}
            return
        env, pad, link, nrm, N, pos, frc = got
        P, L = len(self.pads), self.L
        size = self.B * P * L                               # a pair's key: its index in (B, P, L)
        key = (env * P + pad) * L + link
        Ns = np.bincount(key, weights=N, minlength=size)
        nN = np.bincount((3 * key[:, None] + np.arange(3)).ravel(), weights=(N[:, None] * nrm).ravel(),
                         minlength=3 * size).reshape(size, 3)
        keys = np.flatnonzero(Ns > 0.0)
        if self.fast:
            ang, quat = self._ang, self._quat
        else:
            ang = _np(self.solver.get_links_ang()).reshape(self.B, L, 3).transpose(1, 0, 2)
            quat = _np(self.solver.get_links_quat()).reshape(self.B, L, 4).transpose(1, 0, 2)
        dt, mu, imax = self.dt, self.mu, self.i_max
        pairs, links = [], {}
        for kk, Nk, (sx, sy, sz) in zip(keys.tolist(), Ns[keys].tolist(), nN[keys].tolist()):
            norm = math.sqrt(sx * sx + sy * sy + sz * sz)
            if norm <= 0.0:
                continue
            nx, ny, nz = sx / norm, sy / norm, sz / norm      # the pair's normal, from the pad into the link
            b, rest = divmod(kk, P * L)
            p, lk = divmod(rest, L)
            pl = self._pads[p]
            (ax, ay, az), (px, py, pz) = ang[lk, b].tolist(), ang[pl, b].tolist()
            w = (ax - px) * nx + (ay - py) * ny + (az - pz) * nz
            # n in the link's frame (its world quaternion's inverse rotation), then I = 1 / (n . I^-1 n)
            qw, ux, uy, uz = quat[lk, b].tolist()
            a, d = qw * qw - (ux * ux + uy * uy + uz * uz), 2.0 * (ux * nx + uy * ny + uz * nz)
            mx = a * nx + d * ux - 2.0 * qw * (uy * nz - uz * ny)
            my = a * ny + d * uy - 2.0 * qw * (uz * nx - ux * nz)
            mz = a * nz + d * uz - 2.0 * qw * (ux * ny - uy * nx)
            (j00, j01, j02), (j10, j11, j12), (j20, j21, j22) = self._iinv[lk]
            s = mx * (j00 * mx + j01 * my + j02 * mz) + my * (j10 * mx + j11 * my + j12 * mz) \
                + mz * (j20 * mx + j21 * my + j22 * mz)
            inertia = 1.0 / max(s, 1.0 / imax)
            k, c = self.alpha * inertia / (dt * dt), self.beta * inertia / dt
            prev = self.anchors.get(kk)
            pairs.append((kk, b, p, lk, pl, nx, ny, nz, Nk, w, inertia, k, c, prev))
            t = 0.0 if prev is None else -k * prev        # the spring's torque on the link about n, as it stands
            acc = links.setdefault((b, lk), [0.0, 0.0, 0.0, 0.0])   # per link: the springs' torque (world), mu N
            acc[0] += t * nx
            acc[1] += t * ny
            acc[2] += t * nz
            acc[3] += mu * Nk
        # the release, on a free part whose springs hold more than the deadband and that touches nothing but the
        # gripper: the pads' contacts' moment on it about its centre of pressure q (each pad's patch and the couple
        # of the pads' friction forces); what of it opposes the springs' torque, beyond the deadband, comes off the
        # springs once it has done so for the hold
        keep, moment, held, n_hold = {}, {}, {}, round(self.hold / dt)
        la_all, lb_all, C_all = self._ab
        robot = self.robot
        for (b, lk), (tx, ty, tz, lim_l) in links.items():
            t = math.sqrt(tx * tx + ty * ty + tz * tz)
            if t <= self.deadband * lim_l or not self.free_part[lk]:
                continue
            if self.B > 1:
                la_b, lb_b = la_all[b * C_all:(b + 1) * C_all], lb_all[b * C_all:(b + 1) * C_all]
            else:
                la_b, lb_b = la_all, lb_all
            if (((la_b == lk) & ~robot[lb_b]) | ((lb_b == lk) & ~robot[la_b])).any():
                continue                                    # something else touches it: its load may need the springs
            sel = np.flatnonzero((env == b) & (link == lk))
            Nl, xl, fl = N[sel], pos[sel] - pos[sel[0]], frc[sel]
            x0, x1, x2, f0, f1, f2 = xl[:, 0], xl[:, 1], xl[:, 2], fl[:, 0], fl[:, 1], fl[:, 2]
            qx, qy, qz = (Nl @ xl / Nl.sum()).tolist()
            ex, ey, ez = float((x1 * f2 - x2 * f1).sum()), float((x2 * f0 - x0 * f2).sum()), \
                float((x0 * f1 - x1 * f0).sum())
            fx, fy, fz = fl.sum(0).tolist()
            gx, gy, gz = ex - qy * fz + qz * fy, ey - qz * fx + qx * fz, ez - qx * fy + qy * fx
            moment[(b, lk)] = (gx, gy, gz)
            excess = -(gx * tx + gy * ty + gz * tz) / t - self.deadband * lim_l
            if excess > 0.0:
                n = held[(b, lk)] = self._held.get((b, lk), 0) + 1
                if n > n_hold:
                    keep[(b, lk)] = max(0.0, 1.0 - self.release * excess / t)
        self._held = held
        anchors, out, torques = {}, [], []
        nan = (math.nan, math.nan, math.nan)
        for kk, b, p, lk, pl, nx, ny, nz, Nk, w, inertia, k, c, prev in pairs:
            phi = 0.0 if prev is None else prev * keep.get((b, lk), 1.0) + w * dt
            lim = mu * Nk
            tau = -(k * phi + c * w)
            slip = abs(tau) > lim
            if slip:
                tau = lim if tau > 0.0 else -lim
                phi = -tau / k
            anchors[kk] = phi
            torques.append((b, lk, pl, tau * nx, tau * ny, tau * nz))
            gx, gy, gz = moment.get((b, lk), nan)
            out.append((b, p, lk, (nx, ny, nz), Nk, w, phi, tau, slip, inertia, gx * nx + gy * ny + gz * nz))
        self.anchors, self._last = anchors, out
        if torques:
            self._apply(torques)

    def _apply(self, torques) -> None:
        """Add each (env, link, pad, tx, ty, tz) world torque to the link, and its opposite to the pad, for the next
        physics step."""
        if self.fast:
            f = self._applied                               # minus the applied torque, as Genesis stores it
            for b, lk, pl, tx, ty, tz in torques:
                f[lk, b] -= (tx, ty, tz)
                f[pl, b] += (tx, ty, tz)
            return
        T = np.zeros((self.B, self.L, 3))
        for b, lk, pl, tx, ty, tz in torques:
            T[b, lk] += (tx, ty, tz)
            T[b, pl] -= (tx, ty, tz)
        idx = np.unique([i for b, lk, pl, *_ in torques for i in (lk, pl)])
        T = T[:, idx].astype(np.float32)
        self.solver.apply_links_external_torque(T if self.batched else T[0], links_idx=idx)

    def post_step(self) -> None:
        self.fresh[:] = False


# ── the base ─────────────────────────────────────────────────────────────────────────────────────────────────────
class ContactBenchEnv(BaseEnv):
    """Base of the ContactBench tasks (see the module docstring)."""

    TASK: str = ""                   # registered as cb_<TASK>
    NAME: str = ""                   # ContactBench's task name, verbatim
    WEB_ID: str = ""                 # the website's task number (01..32, C01..C05)
    PAPER_ID: str = ""               # the paper's Table C1 number
    SKILLS: tuple[str, ...] = ()
    SUCCESS_CRITERION: str = ""      # the paper's criterion, verbatim
    AXES: tuple[Axis, ...] = ()
    HORIZON: int = 600               # control steps
    SIM_DT: float = SIM_DT
    SUBSTEPS: int = 1                # physics substeps per SIM_DT step (KEYRING_SUBSTEPS with the kit's keyring)
    # the gripper's finger drive in this task (ContactBench's simulation sets its finger stiffness and force cap
    # per task as well); None keeps the gripper's own values
    GRIP_KP: float | None = 5000.0   # N/m per finger
    GRIP_FORCE: float | None = 40.0  # N per finger
    STIFFEN_FINGERS: bool = True     # give the fingers the kit's contact impedance (cb.stiffen)
    # the UMI's elastomer pads (module docstring): their friction, the contact time constant of the pads and of the
    # finger frames under them, and Genesis's no-slip pass against friction creep
    PAD_MU: float | None = 1.4
    PAD_TIMECONST: float | None = 0.010
    NOSLIP_ITERATIONS: int = 40
    PAD_TORSION_MU: float | None = PAD_TORSION_MU    # m, the pads' torsional friction (PadTorsion); None: off
    # ramp the arm's joint targets over each control step (as a robot's motion generator does) instead of jumping
    # them at the control rate: a jump's first physics step puts tens of N through whatever the gripper holds
    SMOOTH_ARM: bool = True
    BATCH_DOFS_INFO: bool = False    # per-env dof parameters (needed by ThreadFriction with n_envs > 1)

    VIEWER_SHADOWS = False

    @classmethod
    def resolve_variant(cls, variant: str = "") -> dict[str, str]:
        return parse_variant(cls.AXES, variant, cls.TASK)

    @classmethod
    def variant_names(cls) -> list[str]:
        """Every canonical name of this task (the product of its axes, minus combinations the task rejects)."""
        import itertools

        names = []
        for toks in itertools.product(*[list(a.values) for a in cls.AXES]):
            chosen = {a.name: t for a, t in zip(cls.AXES, toks)}
            if cls.valid_combination(chosen):
                names.append(canonical_name(cls.TASK, cls.AXES, chosen))
        return names

    @classmethod
    def valid_combination(cls, chosen: dict[str, str]) -> bool:
        return True

    def __init__(self, *, robot, cameras, sim, render_mode: str | None = None, variant: str = "",
                 seed: int | None = None, **scene_kw):
        self.chosen = self.resolve_variant(variant)
        if not self.valid_combination(self.chosen):
            raise ValueError(f"cb_{self.TASK}: the kit has no variant {'-'.join(self.chosen.values())}")
        self.task_name = canonical_name(self.TASK, self.AXES, self.chosen)
        self.parts: list[Part] = []
        self._hooks: list = []
        self._rng = np.random.default_rng(seed)
        n_envs = int(sim.n_envs)
        scene_kw.setdefault("rigid_options", gs.options.RigidOptions(
            enable_joint_limit=True, use_gjk_collision=True, constraint_timeconst=2.0 * self.SIM_DT,
            batch_dofs_info=bool(self.BATCH_DOFS_INFO and n_envs > 1), noslip_iterations=int(self.NOSLIP_ITERATIONS)))
        self._B = max(1, n_envs)
        dev = torch.device("cpu")
        self._peak_force = torch.zeros(self._B, device=dev)
        self._peak_raw = torch.zeros(self._B, device=dev)
        self._wrist_buf = torch.zeros(self._B, max(1, round(WRIST_FORCE_WINDOW_S / self.SIM_DT)), 3, device=dev)
        self._wrist_k = 0
        self._stage = torch.zeros(self._B, dtype=torch.long, device=dev)
        self._unstable = torch.zeros(self._B, dtype=torch.bool, device=dev)
        self._criteria_cache: dict[str, torch.Tensor] = {}
        super().__init__(robot_options=robot, cameras_options=cameras, sim_options=sim, render_mode=render_mode,
                         seed=seed, sim_dt=self.SIM_DT, substeps=self.SUBSTEPS, horizon=self.HORIZON, **scene_kw)
        self._peak_force = self._peak_force.to(self.device)
        self._peak_raw = self._peak_raw.to(self.device)
        self._wrist_buf = self._wrist_buf.to(self.device)
        self._stage = self._stage.to(self.device)
        self._unstable = self._unstable.to(self.device)

    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        return super().reset(seed=seed, options=options)

    def value(self, axis: str):
        """The value of an axis in this variant."""
        a = next(x for x in self.AXES if x.name == axis)
        return a.values[self.chosen[axis]]

    # ── scene helpers (call in _setup_scene) ──
    def add_part(self, v, *, pos=(0.5, 0.0, 0.0), yaw: float = 0.0, fixed: bool = True, role: str | None = None,
                 **morph_kw) -> Part:
        """Add a kit object (a cb.Variant / cb.Installed, or an (asset, variant) pair) to the scene."""
        if isinstance(v, tuple):
            v = cb.variant(*v)
        f = rooted_file(str(v.file(role)))
        ent = self.scene.add_entity(gs.morphs.MJCF(file=f, pos=tuple(float(x) for x in pos), quat=yaw_quat(yaw),
                                                   **morph_kw))
        p = Part(v=v, entity=ent, fixed=fixed, role=role)
        self.parts.append(p)
        return p

    def add_thread(self, part: Part, preload0: float | None = None) -> cb.ThreadFriction:
        """The load-dependent friction of an installed threaded pair, stepped with every physics step."""
        h = cb.ThreadFriction(self.scene, part.entity, part.v, preload0=preload0)
        part.hooks.append(h)
        self._hooks.append(h)
        return h

    def place(self, part: Part, xy, yaw: float = 0.0, z: float | None = None, envs_idx=None) -> None:
        """Put a part's base on the table at (x, y) with yaw (or at height z)."""
        n = self._n(envs_idx)
        z = TABLE_Z - part.z_lo if z is None else z
        pos = torch.tensor([[float(xy[0]), float(xy[1]), float(z)]], device=self.device).repeat(n, 1)
        quat = torch.tensor([yaw_quat(yaw)], device=self.device).repeat(n, 1)
        if self.n_envs <= 1:
            pos, quat = pos[0], quat[0]
        part.entity.set_pos(pos, envs_idx=envs_idx)
        part.entity.set_quat(quat, envs_idx=envs_idx)

    def _n(self, envs_idx) -> int:
        return self._B if envs_idx is None else len(envs_idx)

    def joint_q(self, part: Part, joint: str) -> torch.Tensor:
        """(B,) position of a part's joint (by the manifest's joint key or the file's joint name)."""
        name = part.v.joints.get(joint, joint)
        j = part.entity.get_joint(name)
        q = part.entity.get_dofs_position([j.dofs_idx_local[0]])
        return q.reshape(self._B)

    def set_joint_q(self, part: Part, joint: str, q, envs_idx=None) -> None:
        name = part.v.joints.get(joint, joint)
        j = part.entity.get_joint(name)
        n = self._n(envs_idx)
        val = torch.as_tensor(q, dtype=torch.float32, device=self.device).reshape(-1)
        if val.numel() == 1:
            val = val.repeat(n)
        val = val.reshape(n, 1) if self.n_envs > 1 else val.reshape(1)
        part.entity.set_dofs_position(val, [j.dofs_idx_local[0]], envs_idx=envs_idx, zero_velocity=True)

    # ── the robot ──
    def grasp_point(self) -> torch.Tensor:
        """(B, 3) the point between the fingertip pads (the tactile links' centres), or the robot's TCP."""
        links = tuple(getattr(self.robot.gripper, "tactile_links", ()) or ())
        if links and hasattr(self.robot, "hand_ent"):
            ps = []
            for name in links:
                aabb = self.robot.hand_ent.get_link(name).get_AABB()
                ps.append(aabb.reshape(-1, 2, 3).mean(dim=1))
            return (sum(ps) / len(ps)).reshape(self._B, 3)
        return self.robot.get_obs()["tcp_pos"].reshape(self._B, 3) if hasattr(self.robot, "get_obs") else None

    def wrist_force_vec(self) -> torch.Tensor:
        """(B, 3) net contact force on the gripper (what a wrist force/torque sensor reads, without the gripper's
        own weight), this physics step."""
        ent = getattr(self.robot, "hand_ent", None)
        if ent is None:
            return torch.zeros(self._B, 3, device=self.device)
        f = ent.get_links_net_contact_force()          # (B, n_links, 3) or (n_links, 3)
        return f.reshape(self._B, -1, 3).sum(dim=1)

    def wrist_force(self) -> torch.Tensor:
        """(B,) magnitude of :meth:`wrist_force_vec`."""
        return self.wrist_force_vec().norm(dim=-1)

    def robot_contact(self, part: Part) -> torch.Tensor:
        """(B,) total contact force between the robot (arm and gripper) and a part."""
        out = torch.zeros(self._B, device=self.device)
        for ent in {id(e): e for e in (self.robot.arm_ent, getattr(self.robot, "hand_ent", None)) if e}.values():
            c = ent.get_contacts(with_entity=part.entity)
            if not c or "force_a" not in c:
                continue
            f = torch.as_tensor(c["force_a"], device=self.device).reshape(self._B, -1, 3).norm(dim=-1)
            if "valid_mask" in c:
                f = f * torch.as_tensor(c["valid_mask"], device=self.device).reshape(self._B, -1)
            out += f.sum(dim=1)
        return out

    def arm_speed(self) -> torch.Tensor:
        """(B,) largest arm joint speed (rad/s)."""
        v = self.robot.arm_ent.get_dofs_velocity()
        return v.reshape(self._B, -1).abs().max(dim=1).values

    def _apply_grip(self) -> None:
        ent = getattr(self.robot, "hand_ent", None)
        if ent is None or (self.GRIP_KP is None and self.GRIP_FORCE is None):
            return
        idx = [i for i in range(ent.n_dofs)]
        g = self.robot.gripper
        dof = int(getattr(g, "dof", len(idx)) or len(idx))
        idx = idx[-dof:]
        if self.GRIP_KP is not None:
            ent.set_dofs_kp(torch.full((len(idx),), float(self.GRIP_KP)), idx)
        if self.GRIP_FORCE is not None:
            f = float(self.GRIP_FORCE)
            ent.set_dofs_force_range(torch.full((len(idx),), -f), torch.full((len(idx),), f), idx)

    # ── BaseEnv hooks ──
    def _setup_scene(self) -> None:
        self._build_scene()

    def _build_scene(self) -> None:
        """Add the task's parts (with add_part)."""
        raise NotImplementedError

    def _after_build(self) -> None:
        """Once, after the scene is built and before the first episode: per-entity settings."""
        for p in self.parts:
            cb.stiffen(p.entity)
            aabb = p.entity.get_AABB().reshape(-1, 2, 3)[0]
            p.z_lo = float(aabb[0, 2]) - float(p.entity.get_pos().reshape(-1, 3)[0, 2])
        if self.STIFFEN_FINGERS and getattr(self.robot, "hand_ent", None) is not None:
            cb.stiffen(self.robot.hand_ent)
        self._apply_pad_model()
        self._apply_grip()
        self._arm_ramp_install()

    def _apply_pad_model(self) -> None:
        """PAD_MU on the fingertip pads, PAD_TIMECONST on the pads and the finger frames they sit on, and the pads'
        torsional friction (``self.pad_torsion``, a :class:`PadTorsion` stepped with every physics step)."""
        self.pad_torsion = None
        hand = getattr(self.robot, "hand_ent", None)
        if hand is None:
            return
        names = tuple(getattr(self.robot.gripper, "tactile_links", ()) or ())
        for name in names:
            pad = hand.get_link(name)
            frame = hand.links[pad.parent_idx - hand.link_start]
            if self.PAD_MU is not None:
                for g in pad.geoms:
                    g.set_friction(self.PAD_MU)
            if self.PAD_TIMECONST is not None:
                for g in (*pad.geoms, *frame.geoms):
                    sp = g.sol_params.cpu().numpy().copy()
                    sp[0] = self.PAD_TIMECONST
                    g.set_sol_params(sp)
        if names and self.PAD_TORSION_MU is not None:
            self.pad_torsion = PadTorsion(self, mu=self.PAD_TORSION_MU)

    # ── the arm's target ramp (SMOOTH_ARM) ──
    def _arm_ramp_install(self) -> None:
        self._arm_ctrl = getattr(self.robot, "arm_ctrl", None) if self.SMOOTH_ARM else None
        self._arm_from = self._arm_to = None
        self._arm_k = 0
        self._arm_fresh = torch.ones(self._B, dtype=torch.bool, device=self.device)
        if self._arm_ctrl is None:
            return
        ctrl, send = self._arm_ctrl, self._arm_ctrl._control_position
        self._arm_send = send

        def capture(target):
            t = ctrl._expect_2d(target, ctrl.dof).to(self.device).clone()
            q = ctrl.entity.get_dofs_position(ctrl.dofs_idx).reshape(t.shape).to(self.device)
            prev = self._arm_to if self._arm_to is not None else q
            self._arm_from = torch.where(self._arm_fresh.reshape(-1, 1), q, prev)
            self._arm_fresh[:] = False
            self._arm_to = t
            self._arm_k = 0

        ctrl._control_position = capture

    def _arm_ramp_step(self) -> None:
        if getattr(self, "_arm_ctrl", None) is None or self._arm_to is None:
            return
        n = self._n_phys_per_ctrl
        self._arm_k = min(self._arm_k + 1, n)
        a = self._arm_k / n
        cmd = self._arm_from + a * (self._arm_to - self._arm_from)
        if bool(self._arm_fresh.any()):
            # an env reset since its last command holds where the reset put it: the last episode's target must not
            # drive the arm during the reset step (it did, and episodes then depended on the episode before them)
            ctrl = self._arm_ctrl
            q = ctrl.entity.get_dofs_position(ctrl.dofs_idx).reshape(cmd.shape).to(cmd.device)
            cmd = torch.where(self._arm_fresh.reshape(-1, 1), q, cmd)
        self._arm_send(cmd)

    def _on_episode_start(self, envs_idx) -> None:
        if not getattr(self, "_cb_built", False):
            self._after_build()
            self._cb_built = True
        idx = slice(None) if envs_idx is None else envs_idx
        self._peak_force[idx] = 0.0
        self._peak_raw[idx] = 0.0
        self._wrist_buf[idx] = 0.0
        self._stage[idx] = 0
        self._unstable[idx] = False
        self._arm_fresh[idx] = True          # the next arm command ramps from where the reset put the arm
        self._reset_task(envs_idx)
        for p in self.parts:
            if getattr(p.v, "dof_forces", None):
                cb.apply_dof_forces(p.entity, p.v, envs_idx=envs_idx)
            for h in p.hooks:
                h.reset(envs_idx=None if envs_idx is None else np.asarray(torch.as_tensor(envs_idx).cpu()))
        if getattr(self, "pad_torsion", None) is not None:
            self.pad_torsion.reset(None if envs_idx is None else np.asarray(torch.as_tensor(envs_idx).cpu()))

    def _reset_task(self, envs_idx) -> None:
        """Put the task's parts in their start state (positions sampled with self._rng)."""

    def _scene_step_with_robot_hooks(self) -> None:
        if getattr(self, "_cb_built", False):
            self._arm_ramp_step()
        for h in self._hooks:
            h.pre_step()
        torsion = getattr(self, "pad_torsion", None)
        if torsion is not None:
            torsion.pre_step()              # after the hooks: a start hook may have set the scene's state
        super()._scene_step_with_robot_hooks()
        if torsion is not None:
            torsion.post_step()
        for h in self._hooks:
            h.post_step()
        if getattr(self, "_cb_built", False):
            f = self.wrist_force_vec().to(self._peak_force.device)
            self._peak_raw = torch.maximum(self._peak_raw, f.norm(dim=-1))
            self._wrist_buf[:, self._wrist_k % self._wrist_buf.shape[1]] = f
            self._wrist_k += 1
            self._peak_force = torch.maximum(self._peak_force, self._wrist_buf.mean(dim=1).norm(dim=-1))
            self._track()
            self._recover_unstable()

    def _recover_unstable(self) -> None:
        """Every physics step: put an env whose simulation blew up back to the scene's initial state, and mark its
        episode as failed (module docstring, Success).  Genesis flags such an env (non-finite constraint forces or
        accelerations) and raises at the start of a later step, which ends every env of the batch; other flags (its
        buffers overflowing) are left for it to raise."""
        # genesis.utils.array_class can only be imported once Genesis is initialised
        import genesis.utils.array_class as array_class
        from genesis.utils.misc import qd_to_torch

        rs = self.scene.sim.rigid_solver
        errno = qd_to_torch(rs._errno).reshape(-1).to(torch.int64)
        flagged = errno != 0
        if not bool(flagged.any()):
            return
        nan_bits = int(array_class.ErrorCode.INVALID_FORCE_NAN) | int(array_class.ErrorCode.INVALID_ACC_NAN)
        bad = (flagged & ((errno & ~nan_bits) == 0)).cpu()
        if not bool(bad.any()):
            return
        self._unstable |= bad.reshape(self._unstable.shape).to(self._unstable.device)
        envs_idx = None if self.n_envs <= 1 else bad.nonzero().reshape(-1)
        sim = self.scene.sim
        for solver, state in zip(sim._solvers, self.scene._init_state):
            if solver is rs:
                # the rigid solver alone: Scene.reset would also restart the scene's clock for every env
                solver.set_state(0, state, envs_idx)

    def _track(self) -> None:
        """Every physics step: update the task's episode state (stages reached, events seen)."""

    def _criteria(self) -> dict[str, torch.Tensor]:
        """{check name: (B,) bool}: ContactBench's success criterion split into checks."""
        return {}

    def _progress(self) -> torch.Tensor:
        """(B,) the task's stages reached, 0..1."""
        n = max(1, len(self.STAGES))
        return self._stage.float() / n

    STAGES: tuple[str, ...] = ()

    def reach_stage(self, k: int, mask: torch.Tensor) -> None:
        """Record stage k (1-based) as reached where mask holds (stages are reached in order)."""
        mask = mask.to(self._stage.device)
        ok = mask & (self._stage >= k - 1)
        self._stage = torch.where(ok, torch.maximum(self._stage, torch.full_like(self._stage, k)), self._stage)

    def _is_success(self, obs) -> torch.Tensor:
        crit = self._criteria()
        self._criteria_cache = crit
        if not crit:
            return torch.zeros(self._B, dtype=torch.bool, device=self.device)
        ok = torch.ones(self._B, dtype=torch.bool, device=self.device)
        for v in crit.values():
            ok &= v.to(self.device).reshape(self._B)
        return ok & ~self._unstable.to(self.device)

    def _is_failure(self, obs) -> torch.Tensor:
        base = torch.as_tensor(super()._is_failure(obs), dtype=torch.bool, device=self.device).reshape(self._B)
        return base | self._unstable.to(self.device)

    def _get_info(self, obs) -> dict[str, Any]:
        info = super()._get_info(obs) if hasattr(super(), "_get_info") else {}
        info = dict(info or {})
        info["task_name"] = self.task_name
        info["criteria"] = {k: v.reshape(self._B) for k, v in self._criteria_cache.items()}
        info["progress"] = self._progress()
        info["peak_wrist_force_N"] = self._peak_force.clone()
        info["peak_wrist_force_raw_N"] = self._peak_raw.clone()
        info["wrist_force_over_limit"] = self._peak_force > WRIST_FORCE_LIMIT_N
        info["sim_unstable"] = self._unstable.clone()
        return info

    def _get_extra_obs(self) -> dict[str, torch.Tensor]:
        out = {}
        gp = self.grasp_point()
        if gp is not None:
            out["grasp_point"] = gp
        out.update(self._task_obs())
        # DexSuite's convention: (k,) with one env, (B, k) with several
        return {k: (v.reshape(self._B, -1)[0] if self.n_envs <= 1 else v.reshape(self._B, -1)) for k, v in out.items()}

    def _task_obs(self) -> dict[str, torch.Tensor]:
        """The task's own state observations ((B, k) tensors)."""
        return {}
