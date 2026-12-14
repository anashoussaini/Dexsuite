"""ContactBench door tasks: the kit's door lying flat, its leaf on a hinge, a doorknob module and a lock on the leaf.

``cb_turn_door_handle``  Turn door handle to open door (website task 30, paper task 29).

    Turn the door handle fully to unlock the door, then open the door.  Success: the door is opened by at least 5
    degrees, such that it is visually obvious that the door has been unlocked.

    Name tokens: the doorknob module's ``handle1`` (default) / ``handle2``, its return spring ``s5`` (default)
    ``s7p5`` ``s10`` (mm), its rotation to unlock ``u40`` ``u48`` ``u60`` (default) ``u72`` ``u80`` (deg):
    ``cb_turn_door_handle-handle2-s10-u72``.

``cb_turn_doorknob``  Turn doorknob to open door (website task 29, paper task 28).

    Turn the doorknob fully to unlock the door, then open the door.  Success: as above.

    Name tokens: the knob ``knob1d50`` ``knob1d55`` (default) ``knob1d60`` ``knob2d50`` ``knob2d55`` ``knob2d60``
    (doorknob 1 or 2, diameter in mm), the return spring ``s5`` (default) ``s7p5`` ``s10``, the rotation to unlock
    ``u40`` ``u48`` ``u60`` (default) ``u72`` ``u80``: ``cb_turn_doorknob-knob2d50-s10-u80``.

``cb_turn_key``  Turn key to unlock door (website task 28, paper task 27).

    Key 1 starts in the locked door's lock: turn it until the deadbolt is out of the strike, let go and move away.
    Name tokens: the lock's rotation to unlock ``u90`` (default) ``u180`` ``u270`` ``u360``: ``cb_turn_key-u360``.

``cb_insert_key``  Insert key into lock (website task 22, paper task 21).

    Key 1 starts pinched in the hand: insert it into the locked door's lock, let go and move away.  No name tokens.

``cb_unlock_and_open_door``  Unlock and open door (website task C03, paper task C2.3).

    The keychain (the keyring with key 1, key 2, key 3 and the key fob) hangs on the hanging board beside the locked
    door: take it off the board, unlock the lock with key 1, then turn the doorknob and open the door at least
    5 degrees.  No name tokens.

The door is the kit's ``door`` (``cb.door``): the frame fixed on the table, the leaf turning about the hinge (0 at the
closed stop, negative = open, the strike edge lifting).  The doorknob module's latch (handle and knob tasks) or the
lock's deadbolt (key tasks) holds the leaf shut until the grip or the key has drawn it out of the strike; the module a
task does not use is parked as in ContactBench (``hold_retracted``).  The leaf falls shut when let go, so the handle
and knob episodes end with the door held open, as in ContactBench's reference videos.

Locked is physics, and it is tested: every episode opens with ContactBench's hidden LOCK PROBE, an opening torque of
1.5 N.m (about 3x the leaf's weight moment) applied at the hinge from 0.05 to 0.45 s while the arm is still far away.
``locked_at_start`` passes when the leaf moved less than 0.6 deg (ContactBench's limit) by 0.55 s.  The key tasks
run it in their reset (``_ProbeInReset``), so their episodes start after it, the leaf back on its stop.

The key tasks' start states and checks are documented on their classes.

The UMI's pads use the base's elastomer pad model (``_base.py``: ``PAD_MU``, ``PAD_TIMECONST``,
``NOSLIP_ITERATIONS``, ``PAD_TORSION_MU``).  With it, pads pinching the 50 mm knob at 34-36 N each (the knob task's
35 N finger cap) slip at 29.5-34 N per pad (39.9 N at the onset of slip), so they carry the 1.37 N.m that the 10 mm
spring needs at the 80 deg lock's jamb-clear angle (27.3 N per pad) with at least 8 % to spare.  The pinch cancels
between the two pads: the wrist force (the net contact force on the gripper) peaks at 7.4 N over the knob task's 270
expert episodes, filtered or raw.
"""

from __future__ import annotations

import math

import genesis as gs
import numpy as np
import torch

from dexsuite.environments.single.contactbench._base import (
    KEYRING_SUBSTEPS, SIM_DT, TABLE_Z, Axis, ContactBenchEnv, register_cb_task)
from dexsuite.environments.single.contactbench.pick_place import (
    HOOK_BAR_Z, HOOK_HALF, HOOK_YS, KEY_ASSETS, RING_HALF, RING_R, _ClosedRing, hook_board, hook_polyline,
    linking_number)
from dexsuite.utils import contactbench as cb
from dexsuite.utils.articulation_utils import quat_rotate_wxyz

DEG = math.pi / 180.0

SPRINGS = Axis("Rotation force", {"s5": "s5", "s7p5": "s7p5", "s10": "s10"}, "s5",
               {"s5": "5mm spring", "s7p5": "7.5mm spring", "s10": "10mm spring"})
UNLOCK = Axis("Amount of rotation to unlock", {"u40": "u40", "u48": "u48", "u60": "u60", "u72": "u72", "u80": "u80"},
              "u60", {t: f"{t[1:]}°" for t in ("u40", "u48", "u60", "u72", "u80")})
HANDLES = Axis("Door handle geometry", {"handle1": "handle1", "handle2": "handle2"}, "handle1",
               {"handle1": "Handle 1", "handle2": "Handle 2"})
KNOBS = Axis("Doorknob geometry", {f"knob{k}d{d}": f"knob{k}d{d}" for k in (1, 2) for d in (50, 55, 60)}, "knob1d55",
             {f"knob{k}d{d}": f"Doorknob {k}, {d}mm diameter" for k in (1, 2) for d in (50, 55, 60)})

# the door on the table: its frame footprint centre and yaw (the hinge along world -x, the lever pointing at the
# hinge edge, the strike edge towards the robot's right)
DOOR_XY = (0.50, -0.12)
DOOR_YAW = math.pi / 2
DOOR_XY_BAND = 0.02          # m, uniform in x and y (ContactBench samples start poses on its board)
DOOR_YAW_BAND = 5.0 * DEG    # rad, uniform
OPEN_MIN = 5.0 * DEG         # the paper's criterion
LEAF_MOVED = 1.0 * DEG       # the leaf has moved (ContactBench's check: under 1 deg until the latch is out)
GRIP_R = 0.085               # m, along the bar from the spindle: the radius the kit's springs were measured at
BAR_Z = {"handle1": 0.0725, "handle2": 0.078}   # bar mid-height in the module frame (CAD)
# where flat pads bear on a knob, module frame (CAD): the middle of knob 1's cylindrical band (r = d/2 at z 58-76 mm)
# and knob 2's equator (a sphere, r = d/2 at z 60 mm)
KNOB_GRIP_Z = {"1": 0.067, "2": 0.060}
LOCK_PROBE_NM = 1.5          # N.m, ContactBench's hidden opening torque at the hinge (_door_kit.LOCK_PROBE_NM)
LOCK_PROBE_S = (0.05, 0.45)  # s from the episode start (ContactBench's window)
LOCK_PROBE_READ_S = 0.10     # s after the probe in which the leaf's travel still counts (ContactBench)


class _Park:
    """Holds the door's PARK modules at their stops, at the start of every episode: a part hook, so it runs after the
    base applies the door's preloads (``dof_forces``), whose force control on the spindle would replace the park's
    PD hold."""

    def __init__(self, env):
        self.env = env

    def reset(self, envs_idx=None) -> None:
        for m in self.env.PARK:
            cb.park(self.env.door.entity, self.env.door_v, m, envs_idx=envs_idx)

    def pre_step(self) -> None:
        pass

    def post_step(self) -> None:
        pass


class DoorTask(ContactBenchEnv):
    """A door task: the door, its modules, the leaf's and the bolts' state, the lock probe."""

    SKILLS = ("Articulated Object Manipulation",)
    HORIZON = 500                # control steps (25 s at 20 Hz; the human demos take about 8 s)
    GRIP_KP, GRIP_FORCE = 4000.0, 35.0   # ContactBench's door rows: finger ke 4000 N/m, 35 N
    PARK = ("lock",)             # the module held out of the way
    LOCK_PROBE_MAX_DEG = 0.6     # ContactBench's limit on the leaf's travel under the lock probe

    def door_slug(self) -> str:
        raise NotImplementedError

    def _build_scene(self) -> None:
        self.door_v = cb.door(self.door_slug())
        self.door = self.add_part(self.door_v, pos=(*DOOR_XY, 0.0), yaw=DOOR_YAW)
        self.door.hooks.append(_Park(self))
        info = self.door_v.entry["info"]
        self.km = info["knob_module"]
        self.kp = self.door_v.params["doorknob_module"]
        self.lp = self.door_v.params["lock_module"]

    def _after_build(self) -> None:
        super()._after_build()
        self._hinge_dof = self.door.entity.get_joint(self.door_v.joints["hinge"]).dofs_idx_local[0]
        self._hinge_tau = None
        dev = self.device
        self._ep_steps = torch.zeros(self._B, dtype=torch.long, device=dev)
        self._probe_peak = torch.zeros(self._B, device=dev)
        self._moved_latched = torch.zeros(self._B, dtype=torch.bool, device=dev)
        self._leaf_moved = torch.zeros(self._B, dtype=torch.bool, device=dev)
        self._bolt_cleared = torch.zeros(self._B, dtype=torch.bool, device=dev)

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        dx, dy = r.uniform(-DOOR_XY_BAND, DOOR_XY_BAND, 2)
        yaw = DOOR_YAW + r.uniform(-DOOR_YAW_BAND, DOOR_YAW_BAND)
        self.place(self.door, (DOOR_XY[0] + dx, DOOR_XY[1] + dy), yaw, envs_idx=envs_idx)
        for j in ("hinge", "knob", "latch", "plug", "deadbolt"):
            self.set_joint_q(self.door, j, 0.0, envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        self._ep_steps[idx] = 0
        self._probe_peak[idx] = 0.0
        self._moved_latched[idx] = False
        self._leaf_moved[idx] = False
        self._bolt_cleared[idx] = False
        tau = torch.zeros(self._B, device=self.device) if self._hinge_tau is None else self._hinge_tau.clone()
        tau[idx] = 0.0
        self._hinge_tau = None
        self._set_hinge_torque(tau)

    # ── state ──
    def door_angle(self) -> torch.Tensor:
        """(B,) how far the leaf is open (rad, >= 0)."""
        return (-self.joint_q(self.door, "hinge")).clamp(min=0.0)

    def knob_turn(self) -> torch.Tensor:
        """(B,) the doorknob module's spindle turn towards unlocking (rad, >= 0)."""
        return (-self.joint_q(self.door, "knob")).clamp(min=0.0)

    def latch_clear(self) -> torch.Tensor:
        """(B,) the latch is withdrawn past the strike (the spindle beyond the jamb-clear angle)."""
        return self.knob_turn() >= self.kp["jamb_clear_deg"] * DEG

    def plug_turn(self) -> torch.Tensor:
        """(B,) the lock cylinder's turn towards unlocking (rad, >= 0)."""
        return (-self.joint_q(self.door, "plug")).clamp(min=0.0)

    def deadbolt_retraction(self) -> torch.Tensor:
        """(B,) how far the deadbolt is drawn in from its thrown rest (m)."""
        return self.joint_q(self.door, "deadbolt")

    def deadbolt_clear(self) -> torch.Tensor:
        """(B,) the deadbolt's tip is past the strike jamb's face (ContactBench's 24.49 mm)."""
        return self.deadbolt_retraction() >= self.lp["jamb_clear_mm"] * 1e-3

    def bolt_clear(self) -> torch.Tensor:
        """(B,) every bolt that is not parked is withdrawn past the strike."""
        ok = torch.ones(self._B, dtype=torch.bool, device=self.device)
        if "doorknob" not in self.PARK:
            ok = ok & self.latch_clear()
        if "lock" not in self.PARK:
            ok = ok & self.deadbolt_clear()
        return ok

    def episode_time(self) -> torch.Tensor:
        """(B,) simulated seconds since the episode started."""
        return self._ep_steps.float() * SIM_DT

    def locked_at_start(self) -> torch.Tensor:
        """(B,) the lock probe is over and the leaf moved less than LOCK_PROBE_MAX_DEG under it."""
        done = self.episode_time() > LOCK_PROBE_S[1] + LOCK_PROBE_READ_S
        return done & (self._probe_peak < self.LOCK_PROBE_MAX_DEG * DEG)

    # ── the hinge probes ──
    def _hinge_probe_torque(self, t: torch.Tensor) -> torch.Tensor:
        """(B,) opening torque at the hinge for the next physics step (N.m, >= 0): the lock probe."""
        on = (t >= LOCK_PROBE_S[0]) & (t < LOCK_PROBE_S[1])
        return on.float() * LOCK_PROBE_NM

    def _set_hinge_torque(self, tau: torch.Tensor) -> None:
        if self._hinge_tau is not None and torch.equal(tau, self._hinge_tau):
            return
        self._hinge_tau = tau.clone()
        f = -tau.reshape(self._B, 1) if self.n_envs > 1 else -tau.reshape(1)
        self.door.entity.control_dofs_force(f, [self._hinge_dof])

    def _track(self) -> None:
        self._ep_steps += 1
        t = self.episode_time()
        ang = self.door_angle()
        reading = t <= LOCK_PROBE_S[1] + LOCK_PROBE_READ_S
        self._probe_peak = torch.where(reading, torch.maximum(self._probe_peak, ang), self._probe_peak)
        self._set_hinge_torque(self._hinge_probe_torque(t))
        moved = ang > LEAF_MOVED
        first = moved & ~self._leaf_moved
        self._moved_latched |= first & ~self.bolt_clear()
        self._leaf_moved |= moved
        self._bolt_cleared |= self.bolt_clear()

    def _link_pose(self, link: str):
        lk = self.door.entity.get_link(link)
        return lk.get_pos().reshape(self._B, 3), lk.get_quat().reshape(self._B, 4)

    def _module_point(self, link: str, local) -> torch.Tensor:
        """(B, 3) a point given in a door link's frame (m), in the world."""
        p, q = self._link_pose(link)
        v = torch.as_tensor(local, dtype=p.dtype, device=p.device).expand_as(p)
        return p + quat_rotate_wxyz(q, v)

    def _task_obs(self) -> dict[str, torch.Tensor]:
        leaf_p, leaf_q = self._link_pose("leaf")
        base = self.door.entity.get_pos().reshape(self._B, 3)
        return {
            "door_pos": base,
            "door_quat": self.door.entity.get_quat().reshape(self._B, 4),
            "door_angle": self.door_angle().reshape(self._B, 1),
            "leaf_pos": leaf_p,
            "leaf_quat": leaf_q,
            "knob_turn": self.knob_turn().reshape(self._B, 1),
            "latch_clear": self.latch_clear().float().reshape(self._B, 1),
        }


class _LatchDoorTask(DoorTask):
    """Turn the doorknob module's grip until the latch is out, then lift the leaf at least 5 deg."""

    STAGES = ("grip grasped", "latch cleared", "door opened 5 deg")
    SUCCESS_CRITERION = ("The door is opened by at least 5 degrees, such that it is visually obvious that the door "
                         "has been unlocked.")
    GRIP_NAME = "grip"

    def door_slug(self) -> str:
        return f"{self.value('Rotation force')}-{self.value('Amount of rotation to unlock')}-{self.grip_token()}-u90"

    def grip_token(self) -> str:
        raise NotImplementedError

    def _track(self) -> None:
        super()._track()
        grasped = self.robot_contact(self.door) > 1.0
        self.reach_stage(1, grasped)
        self.reach_stage(2, self.latch_clear())
        self.reach_stage(3, self.door_angle() >= OPEN_MIN)

    def _criteria(self) -> dict[str, torch.Tensor]:
        return {
            "locked_at_start": self.locked_at_start(),
            f"unlocked_by_{self.GRIP_NAME}_then_opened": self._bolt_cleared & ~self._moved_latched,
            "door_opened_5deg": self.door_angle() >= OPEN_MIN,
        }


@register_cb_task
class TurnDoorHandle(_LatchDoorTask):
    """Turn door handle to open door: turn the lever until the latch clears, then lift the leaf at least 5 deg."""

    TASK = "turn_door_handle"
    NAME = "Turn door handle to open door"
    WEB_ID, PAPER_ID = "30", "29"
    AXES = (HANDLES, SPRINGS, UNLOCK)
    STAGES = ("lever grasped", "latch cleared", "door opened 5 deg")
    GRIP_NAME = "handle"

    def grip_token(self) -> str:
        return self.value("Door handle geometry")

    def bar_point(self) -> torch.Tensor:
        """(B, 3) the lever bar's mid-line point GRIP_R from the spindle (world), where ContactBench's expert and
        the spring measurements push."""
        return self._module_point("knob", [0.0, GRIP_R, BAR_Z[self.value("Door handle geometry")]])

    def _task_obs(self) -> dict[str, torch.Tensor]:
        out = super()._task_obs()
        out["bar_point"] = self.bar_point()
        return out


@register_cb_task
class TurnDoorknob(_LatchDoorTask):
    """Turn doorknob to open door: turn the knob until the latch clears, then lift the leaf at least 5 deg."""

    TASK = "turn_doorknob"
    NAME = "Turn doorknob to open door"
    WEB_ID, PAPER_ID = "29", "28"
    AXES = (KNOBS, SPRINGS, UNLOCK)
    STAGES = ("knob grasped", "latch cleared", "door opened 5 deg")
    GRIP_NAME = "knob"

    def grip_token(self) -> str:
        return self.value("Doorknob geometry")

    def knob_diameter(self) -> float:
        """The knob's diameter (m): 50, 55 or 60 mm."""
        return int(self.grip_token().split("d")[1]) * 1e-3

    def knob_point(self) -> torch.Tensor:
        """(B, 3) the point on the spindle axis level with the knob's widest section (world), where flat pads bear."""
        return self._module_point("knob", [0.0, 0.0, KNOB_GRIP_Z[self.grip_token()[4]]])

    def _task_obs(self) -> dict[str, torch.Tensor]:
        out = super()._task_obs()
        out["knob_point"] = self.knob_point()
        return out


# ── the key tasks ──────────────────────────────────────────────────────────────────────────────────────────────────
LOCKS = Axis("Required rotation amount", {t: t for t in cb.DOOR_LOCK_TOKENS}, "u90",
             {"u90": "90°", "u180": "180°", "u270": "270°", "u360": "360°"})
KEY_LIFT = 0.0002            # m, key 1 starts this far above its seat and settles onto the keyway floor (the kit's
#                              door_key probe)
KEY_SEATED_TOL = 0.001       # m, inserted: the key within 1 mm of its seat along the plug axis, ...
KEY_AXIS_TOL = 0.002         # m, ... its tip within 2 mm of the plug axis (the keyway's walls hold it to 0.25 mm) ...
KEY_TILT_TOL = 5.0 * DEG     # ... and its blade within 5 deg of the plug axis
CONTACT_FREE_N = 0.05        # N, robot-object contact below this is no contact (ContactBench's CONTACT_FREE_N)
MOVED_AWAY = 0.08            # m, the hand's travel from where it last touched the task objects (ContactBench)
STILL_SPEED = 0.005          # m/s, the grasp point's speed below which the robot has stopped
STILL_S = 1.0                # s, contact-free and stopped this long (ContactBench's T_STILL)
OPEN_PROBE_STOP = 8.0 * DEG  # the door-can-be-opened probe switches off at 8 deg (ContactBench's PROBE_STOP_DEG)
OPEN_PROBE_S = 1.2           # s, the probe's length (ContactBench's T_PROBE)
KEY_GRIP_TOP = 0.018         # m, the key's bow end this far above the pads' lower edge when it starts in the hand
KEY_GRIP_BAND = (0.0015, 0.0015, 4.0 * DEG)   # uniform bands of the in-hand start: along the pads, across them,
#                                               and the key's tilt in the pinch plane


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of (..., 4) wxyz quaternions."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def _quat_conj(q: torch.Tensor) -> torch.Tensor:
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype, device=q.device)


def _mat_quat(R: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) rotation matrices -> (B, 4) wxyz quaternions."""
    out = []
    for m in R.reshape(-1, 3, 3).tolist():
        m = np.asarray(m)
        t = np.trace(m)
        if t > 0:
            s = 2.0 * math.sqrt(1.0 + t)
            q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        else:
            i = int(np.argmax(np.diag(m)))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = 2.0 * math.sqrt(max(1e-12, 1.0 + m[i, i] - m[j, j] - m[k, k]))
            q = [0.0] * 4
            q[0] = (m[k, j] - m[j, k]) / s
            q[1 + i] = 0.25 * s
            q[1 + j] = (m[j, i] + m[i, j]) / s
            q[1 + k] = (m[k, i] + m[i, k]) / s
        out.append(q)
    return torch.tensor(out, dtype=R.dtype, device=R.device)


class KeyTask(DoorTask):
    """A door task with key 1, a free entity: the lock module turns (the doorknob module is parked, its latch
    withdrawn, as in ContactBench's key task), the key's seat and insertion, the robot's release."""

    PARK = ("doorknob",)
    LOCK_PROBE_MAX_DEG = 1.0     # ContactBench's key task allows the deadbolt's free play up to 1 deg

    def door_slug(self) -> str:
        return f"s5-u60-knob1d55-{self.lock_token()}"

    def lock_token(self) -> str:
        return "u90"

    def _build_scene(self) -> None:
        super()._build_scene()
        self.ks = self.door_v.entry["info"]["key_seat"]
        self.key = self.add_part(cb.variant("key_1"), pos=(0.30, 0.30, 0.05), fixed=False)
        kb = next(iter(self.key.v.entry["bodies"].values()))
        lo, hi = np.asarray(kb["bounds"], float)
        self.key_tip_local = (float(hi[0]), 0.0, 0.0)       # the blade's tip: the key's +x end, on its mid-plane
        self.key_bow_local = (float(lo[0]), 0.0, 0.0)       # the bow's end
        self.key_bow_half_thickness = float(hi[2])          # 1.25 mm

    def _after_build(self) -> None:
        super()._after_build()
        # the seat in the leaf's frame (the leaf closed, as built): the key's seated body pose rides on the leaf
        dev = self.device
        lp, lq = self._link_pose("leaf")
        bp = self.door.entity.get_pos().reshape(self._B, 3)
        bq = self.door.entity.get_quat().reshape(self._B, 4)
        sp = torch.tensor(self.ks["body_pos"], dtype=lp.dtype, device=dev).expand(self._B, 3)
        sq = torch.tensor(self.ks["body_quat"], dtype=lp.dtype, device=dev).expand(self._B, 4)
        w_p = bp + quat_rotate_wxyz(bq, sp)
        w_q = _quat_mul(bq, sq)
        self._seat_p_leaf = quat_rotate_wxyz(_quat_conj(lq), w_p - lp)[0]
        self._seat_q_leaf = _quat_mul(_quat_conj(lq), w_q)[0]
        z = lambda dtype=torch.float32: torch.zeros(self._B, dtype=dtype, device=dev)  # noqa: E731
        self._touched = z(torch.bool)
        self._free_t = z()
        self._still_t = z()
        self._gp_prev = torch.zeros(self._B, 3, device=dev)
        self._gp_touch = torch.zeros(self._B, 3, device=dev)

    def _reset_task(self, envs_idx) -> None:
        super()._reset_task(envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        self._touched[idx] = False
        self._free_t[idx] = 0.0
        self._still_t[idx] = 0.0
        self._gp_prev[idx] = self.grasp_point()[idx]
        self._gp_touch[idx] = self._gp_prev[idx]

    def _seat_from_base(self):
        """((B, 3), (B, 4), (B, 3)) the key's seated pose and the plug axis from the door's base pose, the leaf
        closed (valid in a reset, before the links' poses are updated)."""
        bp = self.door.entity.get_pos().reshape(self._B, 3)
        bq = self.door.entity.get_quat().reshape(self._B, 4)
        sp = torch.tensor(self.ks["body_pos"], dtype=bp.dtype, device=bp.device).expand_as(bp)
        sq = torch.tensor(self.ks["body_quat"], dtype=bp.dtype, device=bp.device).expand_as(bq)
        up = torch.tensor(self.door_v.entry["info"]["lock_module"]["plug_axis"], dtype=bp.dtype,
                          device=bp.device).expand_as(bp)
        return bp + quat_rotate_wxyz(bq, sp), _quat_mul(bq, sq), quat_rotate_wxyz(bq, up)

    def _set_key_pose(self, p: torch.Tensor, q: torch.Tensor, envs_idx=None) -> None:
        if self.n_envs <= 1:
            p, q = p.reshape(-1, 3)[0], q.reshape(-1, 4)[0]
        self.key.entity.set_pos(p, envs_idx=envs_idx, zero_velocity=True)
        self.key.entity.set_quat(q, envs_idx=envs_idx, zero_velocity=True)

    # ── state ──
    def seat_pose(self):
        """((B, 3), (B, 4)) key 1's body pose fully inserted (its tip on the keyway's floor), in the world."""
        lp, lq = self._link_pose("leaf")
        p = lp + quat_rotate_wxyz(lq, self._seat_p_leaf.expand_as(lp))
        return p, _quat_mul(lq, self._seat_q_leaf.expand_as(lq))

    def plug_axis(self):
        """((B, 3), (B, 3)) a point on the lock cylinder's axis and the axis (up, out of the keyway), in the world."""
        p, q = self._link_pose("plug")
        up = torch.tensor([0.0, 0.0, 1.0], dtype=p.dtype, device=p.device).expand_as(p)
        return p, quat_rotate_wxyz(q, up)

    def key_pose(self):
        k = self.key.entity
        return k.get_pos().reshape(self._B, 3), k.get_quat().reshape(self._B, 4)

    def key_point(self, local) -> torch.Tensor:
        p, q = self.key_pose()
        return p + quat_rotate_wxyz(q, torch.as_tensor(local, dtype=p.dtype, device=p.device).expand_as(p))

    def key_out(self) -> torch.Tensor:
        """(B,) how far key 1 is out of its seat along the plug axis (m; 0 = tip on the keyway floor)."""
        sp, _ = self.seat_pose()
        _, up = self.plug_axis()
        return ((self.key_pose()[0] - sp) * up).sum(-1)

    def key_inserted(self) -> torch.Tensor:
        """(B,) key 1 sits in the keyway: within KEY_SEATED_TOL of its seat, its tip on the plug axis and its blade
        along it."""
        pa, up = self.plug_axis()
        tip = self.key_point(self.key_tip_local)
        r = tip - pa
        off = (r - (r * up).sum(-1, keepdim=True) * up).norm(dim=-1)
        _, kq = self.key_pose()
        blade = quat_rotate_wxyz(kq, torch.tensor([1.0, 0.0, 0.0], dtype=kq.dtype, device=kq.device).expand(self._B, 3))
        tilt = torch.arccos((-(blade * up).sum(-1)).clamp(-1.0, 1.0))
        return (self.key_out().abs() < KEY_SEATED_TOL) & (off < KEY_AXIS_TOL) & (tilt < KEY_TILT_TOL)

    def robot_on_task_objects(self) -> torch.Tensor:
        """(B,) total contact force between the robot and the door or the key (N)."""
        return self.robot_contact(self.door) + self.robot_contact(self.key)

    def released_and_clear(self) -> torch.Tensor:
        """(B,) the robot has let go: no contact with the door or the key for STILL_S, its grasp point MOVED_AWAY
        from where it last touched them, and stopped for STILL_S (ContactBench's released_moved_away_still)."""
        away = (self.grasp_point() - self._gp_touch).norm(dim=-1) >= MOVED_AWAY
        return self._touched & (self._free_t >= STILL_S) & (self._still_t >= STILL_S) & away

    def _track(self) -> None:
        super()._track()
        gp = self.grasp_point()
        contact = self.robot_on_task_objects() > CONTACT_FREE_N
        self._touched |= contact
        self._gp_touch = torch.where(contact.unsqueeze(-1), gp, self._gp_touch)
        self._free_t = torch.where(contact, torch.zeros_like(self._free_t), self._free_t + SIM_DT)
        still = (gp - self._gp_prev).norm(dim=-1) / SIM_DT < STILL_SPEED
        self._still_t = torch.where(still, self._still_t + SIM_DT, torch.zeros_like(self._still_t))
        self._gp_prev = gp

    def _task_obs(self) -> dict[str, torch.Tensor]:
        out = super()._task_obs()
        kp, kq = self.key_pose()
        sp, sq = self.seat_pose()
        out.update({"key_pos": kp, "key_quat": kq, "key_out": self.key_out().reshape(self._B, 1),
                    "seat_pos": sp, "seat_quat": sq, "plug_turn": self.plug_turn().reshape(self._B, 1),
                    "deadbolt_retraction": self.deadbolt_retraction().reshape(self._B, 1)})
        return out


PROBE_SETTLE_S = 0.60        # s of physics in the key tasks' reset: the lock probe (0.05-0.45 s), its reads (0.55 s)
#                              and the leaf back on its stop (by 0.6 s), before the robot gets the scene


class _ProbeInReset:
    """A key task whose reset runs the lock probe, so that its episode starts with the door and the key at rest.

    The probe pushes the leaf open until the deadbolt meets the strike (0.25 deg, 1 mm at the leaf's far edge) and
    lets it fall back on its stop at 0.45 s; run in the episode, that was the start's motion (TurnKey's key rode the
    leaf).  After the robot's reset of one env, or of all of them, PROBE_SETTLE_S of physics run with the robot held
    as the reset leaves it (the arm's target its home pose, the fingers as the task sets them; InsertKey's key goes
    into the hand at the first step): the probe, ``locked_at_start``'s reading and TurnKey's key-in-seat read at
    0.55 s happen then, and the episode's clock runs on from there.  The rest of the episode's state (the wrist
    force peaks, the stages, the contact and stillness timers, the grasp point) starts after it.  A reset of some
    envs of a batch leaves the probe in their episodes (stepping the scene would run the other envs')."""

    def _after_build(self) -> None:
        super()._after_build()
        reset0 = self.robot.reset

        def reset(env_idx=None):
            reset0(env_idx)
            if env_idx is None or self.n_envs <= 1:
                self._run_probe()

        self.robot.reset = reset

    def _run_probe(self) -> None:
        arm_to, self._arm_to = getattr(self, "_arm_to", None), None   # the arm's target stays where the reset put it
        for _ in range(int(round(PROBE_SETTLE_S / SIM_DT))):
            self._scene_step_with_robot_hooks()
        self._arm_to = arm_to
        self._peak_force[:] = 0.0
        self._peak_raw[:] = 0.0
        self._wrist_buf[:] = 0.0
        self._stage[:] = 0
        self._touched[:] = False
        self._free_t[:] = 0.0
        self._still_t[:] = 0.0
        self._gp_prev[:] = self.grasp_point()
        self._gp_touch[:] = self._gp_prev


@register_cb_task
class TurnKey(_ProbeInReset, KeyTask):
    """Turn key to unlock door: key 1 starts inserted in the locked door's lock; turn it until the deadbolt is out
    of the strike, let go and move away.

    Name tokens: the lock's rotation to unlock ``u90`` (default) ``u180`` ``u270`` ``u360``: ``cb_turn_key-u270``.

    The key is free (ContactBench welds it into the plug): it sits on the keyway's floor, held by its own weight, and
    turns the plug through the blade's contact with the keyway walls, so the hand must keep it seated as it turns.
    Checks: ``start_locked_key_inserted`` (the lock probe moves the leaf less than 1 deg and the key is in its seat),
    ``key_fully_turned`` (the deadbolt drawn past the strike jamb), ``released_and_clear`` and
    ``door_can_be_opened``: once the robot has let go and stopped, the task applies the lock probe's 1.5 N.m opening
    torque at the hinge again (off at 8 deg, at most 1.2 s) and the leaf must lift at least 5 deg (ContactBench)."""

    TASK = "turn_key"
    NAME = "Turn key to unlock door"
    WEB_ID, PAPER_ID = "28", "27"
    SUCCESS_CRITERION = ("The key is fully turned such that the door can be opened. The robot movement stops after "
                         "terminating the rotation motion, moving away from, and breaking contact with the task "
                         "objects.")
    AXES = (LOCKS,)
    HORIZON = 1200               # 60 s, the paper's limit per rollout (the 270 and 360 deg locks take a regrasp)
    STAGES = ("key grasped", "deadbolt cleared", "released and clear", "door opened by the probe")

    def lock_token(self) -> str:
        return self.value("Required rotation amount")

    def _after_build(self) -> None:
        super()._after_build()
        z = lambda dtype=torch.float32: torch.zeros(self._B, dtype=dtype, device=self.device)  # noqa: E731
        self._key_in_at_start = z(torch.bool)
        self._open_t = z() - 1.0
        self._open_peak = z()

    def _reset_task(self, envs_idx) -> None:
        super()._reset_task(envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        sp, sq, up = self._seat_from_base()
        self._set_key_pose((sp + KEY_LIFT * up)[idx], sq[idx], envs_idx)
        self._key_in_at_start[idx] = False
        self._open_t[idx] = -1.0
        self._open_peak[idx] = 0.0

    def _hinge_probe_torque(self, t: torch.Tensor) -> torch.Tensor:
        on = (super()._hinge_probe_torque(t) > 0) | self._open_on()
        return on.float() * LOCK_PROBE_NM

    def _open_on(self) -> torch.Tensor:
        """(B,) the door-can-be-opened probe is pushing the leaf open."""
        return (self._open_t >= 0) & (self._open_t < OPEN_PROBE_S) & (self._open_peak < OPEN_PROBE_STOP)

    def _track(self) -> None:
        super()._track()
        at_read = self._ep_steps == round((LOCK_PROBE_S[1] + LOCK_PROBE_READ_S) / SIM_DT) + 1
        self._key_in_at_start |= at_read & self.key_inserted()
        # the door-can-be-opened probe: armed once the robot has let go; touching the task objects resets it
        ready = self.released_and_clear()
        self._open_t = torch.where(ready & (self._open_t < 0), torch.zeros_like(self._open_t), self._open_t)
        running = self._open_t >= 0
        self._open_peak = torch.where(running, torch.maximum(self._open_peak, self.door_angle()), self._open_peak)
        self._open_t = torch.where(running, self._open_t + SIM_DT, self._open_t)
        contact = self._free_t <= 0.0
        self._open_t = torch.where(contact, torch.full_like(self._open_t, -1.0), self._open_t)
        self._open_peak = torch.where(contact, torch.zeros_like(self._open_peak), self._open_peak)
        self.reach_stage(1, self.robot_contact(self.key) > 1.0)
        self.reach_stage(2, self.deadbolt_clear())
        self.reach_stage(3, ready)
        self.reach_stage(4, self._open_peak >= OPEN_MIN)

    def _criteria(self) -> dict[str, torch.Tensor]:
        return {
            "start_locked_key_inserted": self.locked_at_start() & self._key_in_at_start,
            "key_fully_turned": self.deadbolt_clear(),
            "released_and_clear": self.released_and_clear(),
            "door_can_be_opened": self._open_peak >= OPEN_MIN,
        }


class _KeyInHand:
    """Key 1 pinched between the pads at the start of an episode: an initial state, not a weld.

    The robot's reset runs after the task's (it opens the gripper), so the key is put in the hand at the first physics
    step after it: the fingers are set to touch the bow's faces, the key is placed between them at rest (its blade
    along the approach, the tip first; its bow's end KEY_GRIP_TOP above the pads' lower edge; offsets along and
    across the pads and a tilt in the pinch plane drawn from KEY_GRIP_BAND) and the finger drives are commanded
    closed, which pinches the 2.5 mm bow with GRIP_KP times the fingers' travel left (about 6 N per pad).  From then
    on only the pads' contact holds it."""

    def __init__(self, env):
        self.env = env
        self.armed = False
        self.offset = (0.0, 0.0, 0.0)

    def reset(self, envs_idx=None) -> None:
        self.armed = True
        self.offset = tuple(float(self.env._rng.uniform(-b, b)) for b in KEY_GRIP_BAND)

    def pre_step(self) -> None:
        if not self.armed:
            return
        self.armed = False
        env, B = self.env, self.env._B
        hand, g = env.robot.hand_ent, env.robot.gripper
        boxes = [hand.get_link(n).get_AABB().reshape(B, 2, 3) for n in g.tactile_links]
        left, right = (b.mean(dim=1) for b in boxes)
        gp = 0.5 * (left + right)
        c = right - left
        c = c / c.norm(dim=-1, keepdim=True)
        a = gp - hand.get_pos().reshape(B, 3)
        a = a - (a * c).sum(-1, keepdim=True) * c
        a = a / a.norm(dim=-1, keepdim=True)
        half = min(float(((b[:, 1] - b[:, 0]).abs() * a.abs()).sum(-1).max()) for b in boxes) / 2
        pad_t = min(float(((b[:, 1] - b[:, 0]).abs() * c.abs()).sum(-1).max()) for b in boxes)
        # the fingers touching the bow's faces, the drives commanded closed (finger drive -> pad gap as
        # in Pilot: the pads' centres are 2 q + q_c apart)
        dofs = list(env.robot.hand_ctrl.dofs_idx)
        q_now = hand.get_dofs_position(dofs).reshape(B, -1).abs().mean(dim=1)
        q_c = (right - left).norm(dim=-1) - 2 * q_now
        thick = 2.0 * abs(env.key_bow_half_thickness)
        q_touch = (thick + pad_t - q_c) / 2
        sign = torch.tensor([1.0 if float(h) > 0 else -1.0 for h in g.q_hi.reshape(-1)], device=env.device)
        pos = q_touch.reshape(B, 1) * sign
        if env.n_envs <= 1:
            pos = pos[0]
        hand.set_dofs_position(pos, dofs, zero_velocity=True)
        hand.control_dofs_position(torch.zeros_like(pos), dofs)
        # the key: x (the blade, tip first) along the approach, z (its thickness) along the closing axis, the way
        # round that faces its bitting as the keyway wants it (a wrist turn of at most 90 deg puts it in), tilted in
        # the pinch plane
        along, across, tilt = self.offset
        _, sq = env.seat_pose()
        z_seat = quat_rotate_wxyz(sq, torch.tensor([0.0, 0.0, 1.0], dtype=sq.dtype, device=sq.device).expand(B, 3))
        z = torch.where((c * z_seat).sum(-1, keepdim=True) >= 0, c, -c)
        y = torch.cross(z, a, dim=-1)
        x = math.cos(tilt) * a + math.sin(tilt) * y
        y = torch.cross(z, x, dim=-1)
        R = torch.stack([x, y, z], dim=-1)
        bow_end = gp + a * (half - KEY_GRIP_TOP + along) + y * across
        p = bow_end - x * env.key_bow_local[0]
        env._set_key_pose(p, _mat_quat(R))

    def post_step(self) -> None:
        pass


@register_cb_task
class InsertKey(_ProbeInReset, KeyTask):
    """Insert key into lock: key 1 starts pinched in the hand above the locked door; insert it into the lock's keyway
    down to its seat, let go and move away.

    No name tokens (the website lists no variations of this task): ``cb_insert_key``.

    The door is the default (``s5-u60-knob1d55-u90``), locked, the doorknob module parked.  The keyway is the kit's
    (the lock module's CAD section as convex pieces, 3.0 x 9.5 mm): key 1's blade slides in with 0.25 mm of
    clearance and seats on the keyway's floor 25.5 mm down; nothing guides it in but its contact with the keyway's
    walls.  (ContactBench left this task out of its simulation: it puts the printed keyway's clearance at 0.01-0.13 mm,
    below what its contact model resolves.)  Checks: ``key_inserted`` (the key within 1 mm of its seat, its tip on
    the plug axis and its blade along it) and ``released_and_clear`` (no contact with the door or the key for 1 s,
    the hand 80 mm from where it let go, and stopped)."""

    TASK = "insert_key"
    NAME = "Insert key into lock"
    WEB_ID, PAPER_ID = "22", "21"
    SKILLS = ("Insertion and Alignment",)
    SUCCESS_CRITERION = ("The key is inserted into the lock. The robot movement stops after terminating the insertion "
                         "motion, moving away from, and breaking contact with the task objects.")
    AXES = ()
    HORIZON = 1200               # 60 s, the paper's limit per rollout
    STAGES = ("key in the keyway", "key inserted", "released and clear")

    def _build_scene(self) -> None:
        super()._build_scene()
        h = _KeyInHand(self)
        self.key.hooks.append(h)
        self._hooks.append(h)

    def _track(self) -> None:
        super()._track()
        self.reach_stage(1, self.key_out() < 0.020)
        self.reach_stage(2, self.key_inserted())
        self.reach_stage(3, self.key_inserted() & self.released_and_clear())

    def _criteria(self) -> dict[str, torch.Tensor]:
        return {"key_inserted": self.key_inserted(), "released_and_clear": self.released_and_clear()}


# ── C03: the keychain on the hanging board, the locked door ──────────────────────────────────────────────────────
BOARD_XY = (0.60, 0.20)      # m, the hanging board's footprint centre: beside the door, on the robot's left
BOARD_XY_BAND = 0.02         # m, uniform in x and y
BOARD_YAW_BAND = 10.0 * DEG  # rad, uniform about its hooks pointing at the robot
RING_X_BAND = (0.010, 0.018)  # m, the ring's plane along its hook's bar from the bar's root (uniform)
# where the band bears in each key's ring hole: the hole's edge towards the bow's end at the first depth where the
# 2.5 mm band fits under its arch, and the band's centre across the hole there (body frame, m; the kit's hulls)
SLOT_TOP = {"key_1": (-0.0212, 0.0002), "key_2": (-0.0212, 0.00015), "key_3": (-0.0233, -0.0001),
            "key_fob": (-0.0160, 0.0)}
THREAD_GAP = 0.0003          # m, the threaded start's clearances: the ring above its bar, each hole's edge inside the
#                              band, the keys apart (in the kit's collision hulls)
SETTLE_S = 1.5               # s of physics at reset: the keys swing down the ring into their rest under the hook
# the start at rest (``UnlockAndOpenDoor._start_at_rest``, bins' START_REST rule).  SETTLE_S alone hands over starts
# that still move: in a 4 s hold with the arm at home after it, key 1 rose 3.9 mm (seed 1) and 5.6 mm (seed 2), still
# rising at the end, and on seed 102 key 3 slid 35 mm off something at about 1.2 s.  So the start runs on, the arm at
# home, in REST_WIN_S windows until in each of the last REST_WINDOWS windows no point of any keychain part came more
# than REST_WINDOW from where it was at the window's start (looked at every REST_SAMPLE_S, so a key swinging back
# counts) and those windows sum to less than REST_SUM: a part that slides inside those 2 s starts the wait again.  A
# start that does not pass within REST_MAX_S is drawn again from the episode's generator (so a seed draws the same
# starts), up to REST_TRIES starts; if none passes, the one closest to passing is drawn once more and handed over,
# flagged
REST_WIN_S = 0.5             # s, one window
REST_SAMPLE_S = 0.01         # s, how often the keychain is looked at inside a window
REST_WINDOW = 0.0005         # m, the largest motion of any point of any keychain part in each window
REST_SUM = 0.002             # m, those largest motions summed over the last REST_WINDOWS windows
REST_WINDOWS = 4             # windows (2 s)
REST_MAX_S = 10.0            # s run on per start drawn, after its SETTLE_S
REST_TRIES = 4               # starts drawn before the fallback
# the keychain's conditioning until the robot first touches it (bins' contact switch, CONDITIONING), per env: from
# the env's reset until the first contact of its arm or hand with its ring or a key, every keychain part has extra dof
# damping (CHAIN_LIN_DAMPING on its free joint's translation, CHAIN_ANG_DAMPING on its rotation); at that contact the
# env's damping goes back to as built for the rest of its episode
CHAIN_LIN_DAMPING = 0.05     # N.s/m
CHAIN_ANG_DAMPING = 5e-6     # N.m.s/rad
RING_OUT_R = RING_R + RING_HALF   # m, the ring's outer radius: a hook through it crosses its plane nearer its centre


def _quat_mat(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) wxyz quaternions -> (..., 3, 3) rotation matrices."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                       dim=-1).reshape(*q.shape[:-1], 3, 3)


class _Hulls:
    """A part's collision hulls in its body frame: per convex piece its box and plane equations (n.x + d <= 0
    inside), and points sampled on every piece's surface (its vertices, face centres and edge middles)."""

    def __init__(self, ent):
        from scipy.spatial import ConvexHull

        p = ent.get_pos().reshape(-1, 3)[0].double()
        R = _quat_mat(ent.get_quat().reshape(-1, 4)[0].double())
        self.pieces, pts = [], []
        for g in ent.geoms:
            V = ((g.get_verts().reshape(-1, 3).double() - p) @ R).cpu().numpy()
            h = ConvexHull(V)
            self.pieces.append((V.min(0), V.max(0), h.equations))
            tri = V[h.simplices]
            pts.append(V)
            for u, v in ((1 / 3, 1 / 3), (0.6, 0.2), (0.2, 0.6), (0.2, 0.2), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
                pts.append(tri[:, 0] + u * (tri[:, 1] - tri[:, 0]) + v * (tri[:, 2] - tri[:, 0]))
        self.points = np.concatenate(pts)

    def near(self, P: np.ndarray, margin: float) -> bool:
        """Whether any of the points P (body frame) lies inside a piece grown by margin."""
        for lo, hi, eq in self.pieces:
            m = ((P > lo - margin) & (P < hi + margin)).all(1)
            if m.any() and bool(((P[m] @ eq[:, :3].T + eq[:, 3]).max(1) < margin).any()):
                return True
        return False


def _apart(A: _Hulls, pa, Ra, B: _Hulls, pb, Rb, margin: float) -> bool:
    """Whether two parts at body poses (p, R) are margin apart: no surface point of either inside the other's pieces
    grown by margin."""
    return not (A.near((B.points @ Rb.T + pb - pa) @ Ra, margin) or B.near((A.points @ Ra.T + pa - pb) @ Rb, margin))


def _key_on_band(c: np.ndarray, R_ring: np.ndarray, asset: str, phi: float, side: float):
    """A key threaded on the ring's band at angle phi (ring frame): radial, its plate across the band with its z
    along side times the band's direction of increasing phi, the edge of its ring hole towards the bow's end
    THREAD_GAP inside the band.  Returns its body position and rotation (world)."""
    rad = R_ring @ np.array([math.cos(phi), math.sin(phi), 0.0])
    kz = side * (R_ring @ np.array([-math.sin(phi), math.cos(phi), 0.0]))
    Rk = np.stack([rad, np.cross(kz, rad), kz], axis=1)
    x_top, y_c = SLOT_TOP[asset]
    return c + (RING_R - RING_HALF - THREAD_GAP) * rad - Rk @ np.array([x_top, y_c, 0.0]), Rk


def _set_pose(ent, p: np.ndarray, R: np.ndarray) -> None:
    ent.set_pos(torch.tensor(p, dtype=torch.float32), zero_velocity=True)
    ent.set_quat(_mat_quat(torch.tensor(R[None], dtype=torch.float32))[0], zero_velocity=True)


@register_cb_task
class UnlockAndOpenDoor(_ClosedRing, _ProbeInReset, KeyTask):
    """Unlock and open door: the keychain hangs on the hanging board beside the locked door; take it off the board,
    unlock the lock with key 1, then turn the doorknob and open the door at least 5 deg.

    No name tokens (the website lists no variations of this task): ``cb_unlock_and_open_door``.

    The door is the default (``s5-u60-knob1d55-u90``) with both modules live: the deadbolt and the latch each hold
    the leaf shut, so the key and the knob must both be turned.  The keychain is the kit's keyring (its split ring as
    the CAD draws it, as in ``pick_place._KeychainTask``) with key 1, key 2, key 3 and the key fob on it, held on by
    contact alone; the board is the kit's hanging board with its hooks' collision rebuilt from their real 6 x 6 mm
    section (``pick_place.hook_board``, the hanging tasks' board).

    Start: the board stands beside the door at (0.60, 0.20) m +- 20 mm, its hooks pointing at the robot +- 10 deg.
    The ring hangs on one of its three hooks, 10-18 mm along the bar from its root, turned at random in its plane.
    The keys, in a random order and each facing either way, are threaded on its band round its bottom: each key's
    ring hole round the band, its plate across it, radial, each key as close to the last as the kit's collision
    hulls allow with THREAD_GAP to spare.  Then SETTLE_S of physics with the arm at home: the keys swing down the
    ring and come to rest under the hook, a row of plates hanging face to face from its band.  The start is handed
    over at rest (``_start_at_rest``): it runs on, the arm at home, until 2 s pass in which no point of the keychain
    moves more than 0.5 mm per 0.5 s and 2 mm in all; one that has not within 10 s is drawn again (4 starts at most,
    then the one closest to passing, flagged).  ``info`` reports the start: ``start_settle_s``, ``start_tries``,
    ``start_sum_mm``, ``start_window_mm``, ``start_still``, ``start_fallback``.  The lock probe runs in the reset after
    the start (``_ProbeInReset``), so the episode starts with the leaf back on its stop.

    Checks: ``locked_at_start`` (the lock probe moves the leaf less than 1 deg), ``keys_off_board`` (the ring has
    come off the board: no hook's centre-line crosses its plane within its outer radius, every key still on it),
    ``unlocked_by_key_1`` (the deadbolt drawn past the strike jamb with key 1 inserted in the lock),
    ``unlocked_then_opened`` (the deadbolt and the latch both out of the strike before the leaf moved 1 deg),
    ``door_opened_5deg`` and ``keychain_intact`` (no part's linking number with the ring changed during the
    episode: ``pick_place._ClosedRing``; the reference is taken when the start at rest is handed over).

    Spin limit (``SPIN_LIMIT_RAD_S``, 100 rad/s; None turns it off).  The keychain's parts are thin and light (key 1:
    1.37 g, principal moments 32, 203 and 234 g.mm^2), and Genesis's default integrator (approximate_implicitfast) takes
    the gyroscopic term at the step's starting velocity, so a free part tumbling in the air gains spin with every step
    until the simulation blows up (``sim_unstable``; key 1 tumbling without the limit: from 60 rad/s within 1.2 s, from
    100 rad/s within 0.45 s, from 300 rad/s within 0.1 s).  Drops do that: in the expert's blow-ups a part that fell out
    of the hand was spun to 200-600 rad/s by its landing contacts and diverged within 10-25 physics steps, and landing
    contacts take a part from under the limit to 300-500 rad/s within a single physics step.  So after every physics
    step of an episode (the lock probe's in the reset included; the start's settling keeps its own redraw on a blow-up),
    a free keychain part (the ring, the keys, the fob) turning faster than the limit has its angular velocity scaled
    back to the limit, its direction kept and its centre of mass's velocity unchanged (``_limit_spin``); below the limit
    nothing is written.  ``info["spin_clamps"]`` counts the episode's clamps (parts x physics steps), so an episode with
    none is, to the bit, the episode without the limit; ``info["spin_peak_rad_s"]`` is the largest rate seen (before a
    clamp).  From the expert's state just before one of its drops, jittered and released: without the limit 7 of 50
    drops blew up, with it none of 40 (it fired in 38).  With it, key 1 spun to 300 rad/s in the air stays at or under
    the limit, finite, for 10 s."""

    TASK = "unlock_and_open_door"
    NAME = "Unlock and open door"
    WEB_ID, PAPER_ID = "C03", "C2.3"
    SKILLS = ("Grasping Thin or Small Objects", "Grasping from Clutter", "In-hand Repositioning",
              "Insertion and Alignment", "Articulated Object Manipulation")
    SUCCESS_CRITERION = ("The door is opened by at least 5 degrees, such that it is visually obvious that the door "
                         "has been unlocked.")
    AXES = ()
    HORIZON = 8400               # control steps, 420 s at 20 Hz (the paper times no C task).  The expert never
                                 # succeeds, so no 1.5 x its slowest success: this lets every dev seed (0-20) reach
                                 # its own failure point.  The longest front half took 228.4 s (seed 17); lay26
                                 # then takes 11.9 s and four re-lays 156.5 s (seed 8, which stops at 305.3 s):
                                 # 396.8 s, with 23 s to spare
    PARK = ()                    # the deadbolt (key 1) and the latch (the knob) both hold the leaf
    MAX_COLLISION_PAIRS = 1500   # thin parts touching at many points: the keys face to face, the band in their holes
    SUBSTEPS = KEYRING_SUBSTEPS  # 1 ms physics: at 2 ms a key can pass through the ring's band (_base, "Physics")
    BATCH_DOFS_INFO = True       # the keychain's conditioning is per env
    STAGES = ("keys off the board", "key 1 in the lock", "deadbolt drawn by key 1", "latch drawn by the knob",
              "door opened 5 deg")
    SPIN_LIMIT_RAD_S: float | None = 100.0     # the free keychain parts' spin limit (class docstring); None: off

    def __init__(self, *, robot, cameras, sim, render_mode: str | None = None, variant: str = "",
                 seed: int | None = None, **scene_kw):
        if int(sim.n_envs) > 1:
            raise NotImplementedError("cb_unlock_and_open_door settles its keychain by physics: one env per scene")
        scene_kw.setdefault("rigid_options", gs.options.RigidOptions(
            enable_joint_limit=True, use_gjk_collision=True, constraint_timeconst=2.0 * self.SIM_DT,
            noslip_iterations=int(self.NOSLIP_ITERATIONS), max_collision_pairs=self.MAX_COLLISION_PAIRS,
            multiplier_collision_broad_phase=24, batch_dofs_info=bool(self.BATCH_DOFS_INFO and int(sim.n_envs) > 1)))
        super().__init__(robot=robot, cameras=cameras, sim=sim, render_mode=render_mode, variant=variant, seed=seed,
                         **scene_kw)

    def _build_scene(self) -> None:
        super()._build_scene()
        self.board = self.add_part(hook_board(), pos=(*BOARD_XY, 0.1), yaw=math.pi)
        self.ring = self.add_part(cb.variant("keyring"), pos=(0.2, -0.5, 0.01), fixed=False)
        self.keychain = {"key1": self.key}
        for i, tok in enumerate(("key2", "key3", "fob")):
            self.keychain[tok] = self.add_part(cb.variant(KEY_ASSETS[tok]), pos=(0.25 + 0.06 * i, -0.5, 0.01),
                                               fixed=False)

    def _after_build(self) -> None:
        home = self.robot.reset                # the robot's own reset, before _ProbeInReset adds the probe to it
        super()._after_build()
        self._robot_home = home
        self._hulls = {tok: _Hulls(p.entity) for tok, p in self.keychain.items()}
        self._spacings: dict = {}
        self._hook_lines = None
        z = torch.zeros(self._B, dtype=torch.bool, device=self.device)
        self._off_board = z.clone()
        self._unlocked_by_key = z.clone()
        self._start_pending = False
        # the conditioning's switch: the keychain's dof damping as built (per env when batched), which geoms are the
        # keychain's and the robot's
        self._chain_ents = [self.ring.entity] + [p.entity for p in self.keychain.values()]
        self._chain_damp_built = [e.get_dofs_damping().clone() for e in self._chain_ents]
        n_geoms = int(self.scene.rigid_solver.n_geoms)
        self._geom_chain = np.zeros(n_geoms, bool)
        for e in self._chain_ents:
            self._geom_chain[e.geom_start:e.geom_end] = True
        self._geom_robot = np.zeros(n_geoms, bool)
        for e in {id(e): e for e in (self.robot.arm_ent, getattr(self.robot, "hand_ent", None)) if e}.values():
            self._geom_robot[e.geom_start:e.geom_end] = True
        self._conditioned = np.zeros(self._B, bool)
        # the spin limit (``_limit_spin``): each free keychain part's first dof and its centre of mass in its body
        # frame, and per env the episode's clamps and largest rate
        self._spin_parts = []
        for e in self._chain_ents:
            assert len(e.links) == 1 and int(e.n_dofs) == 6, "the keychain's parts are single free bodies"
            com = torch.as_tensor(np.asarray(e.links[0].inertial_pos, dtype=np.float64).reshape(3))
            self._spin_parts.append((e, int(e.dof_start), com))
        self._spin_clamps = torch.zeros(self._B, dtype=torch.int64, device=self.device)
        self._spin_peak = torch.zeros(self._B, device=self.device)

    def _reset_task(self, envs_idx) -> None:
        super()._reset_task(envs_idx)          # the door placed, its joints at 0
        idx = slice(None) if envs_idx is None else envs_idx
        self._spin_clamps[idx] = 0             # before the start and the lock probe: an episode's clamps all count
        self._spin_peak[idx] = 0.0
        door = self.door.entity
        self._door_pose = (door.get_pos().clone(), door.get_quat().clone())   # (``_blew_up``)
        self._condition_chain(on=True, envs_idx=envs_idx)
        self._start_pending = True
        self._off_board[:] = False
        self._unlocked_by_key[:] = False

    def _condition_chain(self, *, on: bool, envs_idx=None) -> None:
        """The keychain's conditioning (CHAIN_LIN_DAMPING, CHAIN_ANG_DAMPING) on, or its damping back to as built.

        In the envs envs_idx (None: all); with one env (dofs info not batched) the scene's only env.
        """
        idx = np.arange(self._B) if envs_idx is None else np.asarray(torch.as_tensor(envs_idx).cpu()).reshape(-1)
        batched = bool(self.scene.rigid_solver._options.batch_dofs_info)
        for e, built in zip(self._chain_ents, self._chain_damp_built, strict=True):
            if batched:
                d = built[torch.as_tensor(idx)].clone()
                if on:
                    d[:, :3], d[:, 3:] = CHAIN_LIN_DAMPING, CHAIN_ANG_DAMPING
                e.set_dofs_damping(d, envs_idx=idx)
            else:
                d = built.clone()
                if on:
                    d[:3], d[3:] = CHAIN_LIN_DAMPING, CHAIN_ANG_DAMPING
                e.set_dofs_damping(d)
        self._conditioned[idx] = on

    def _robot_touches_chain(self) -> np.ndarray:
        """(B,) whether the env's arm or hand touches its ring or a key (the collider's contacts of the last step)."""
        col = self.scene.rigid_solver.collider
        n = np.asarray(col._collider_state.n_contacts.to_numpy()).reshape(-1).astype(int)
        out = np.zeros(self._B, bool)
        if not n.any():
            return out
        c = col.get_contacts(as_tensor=True, to_torch=True, keep_batch_dim=True)
        ga = c["geom_a"].reshape(self._B, -1).cpu().numpy().astype(int)
        gb = c["geom_b"].reshape(self._B, -1).cpu().numpy().astype(int)
        for b in range(self._B):
            a, g = ga[b, :n[b]], gb[b, :n[b]]
            out[b] = bool((self._geom_chain[a] & self._geom_robot[g]).any()
                          or (self._geom_chain[g] & self._geom_robot[a]).any())
        return out

    def _scene_step_with_robot_hooks(self) -> None:
        # the start at rest is drawn in the step the base takes after the robot's reset, so that nothing writes the
        # scene's state after its run-on: every write (the door's joints, the robot's home) resets the contact solver,
        # and the keys, resting on their hook in many contacts, then jumped up to 0.9 mm in the next 0.1 s (seed 100)
        if self._start_pending:
            self._start_pending = False
            self.start_report = self._start_at_rest()
            self.start_report["start_door_q_max"] = round(max(
                float(self.joint_q(self.door, j).abs().max()) for j in ("hinge", "knob", "latch", "plug", "deadbolt")),
                6)
            self._gp_prev[:] = self.grasp_point()
            self._gp_touch[:] = self._gp_prev
            self.keychain_rebase()             # the keychain's linking numbers: this start's (``_ClosedRing``)
        elif self._conditioned.any():
            off = self._conditioned & self._robot_touches_chain()
            if off.any():
                self._condition_chain(on=False, envs_idx=np.flatnonzero(off))
        super()._scene_step_with_robot_hooks()

    def _recover_unstable(self) -> None:
        # the base calls this at the end of every physics step of an episode (the lock probe's in the reset included):
        # the spin limit there, then the base's blow-up check
        self._limit_spin()
        super()._recover_unstable()

    def _limit_spin(self) -> None:
        """The spin limit (class docstring), per env: a free keychain part whose angular rate is over
        SPIN_LIMIT_RAD_S has its angular velocity scaled back to the limit, its direction kept, and its frame origin's
        velocity corrected so that its centre of mass keeps its velocity (a Genesis free joint's linear dofs are the
        velocity of the body's frame origin, 2-9 mm from the keys' centres of mass; its angular dofs are the angular
        velocity in the body's frame).  Each part clamped in a step counts one in ``_spin_clamps``; ``_spin_peak`` keeps
        the largest finite rate seen.  Nothing is written to the scene unless a part is over the limit; parts whose
        velocity is not finite are left to the base's blow-up check."""
        lim = self.SPIN_LIMIT_RAD_S
        if lim is None:
            return
        from genesis.utils.misc import qd_to_torch

        vel = qd_to_torch(self.scene.sim.rigid_solver.dofs_state.vel, transpose=True, copy=True)   # (B, n_dofs)
        vel = vel.reshape(self._B, -1)
        dev = self._spin_clamps.device
        for e, d0, com in self._spin_parts:
            v = vel[:, d0:d0 + 6]
            w = v[:, 3:]
            rate = w.norm(dim=-1)
            finite = torch.isfinite(v).all(dim=-1)
            self._spin_peak = torch.maximum(self._spin_peak, torch.where(finite, rate, 0.0).to(self._spin_peak))
            over = finite & (rate > float(lim))
            if not bool(over.any()):
                continue
            idx = over.nonzero().reshape(-1)
            s = (float(lim) / rate[idx]).unsqueeze(-1)                        # (k, 1)
            R = _quat_mat(e.get_quat().reshape(-1, 4).to(v)[idx])            # body -> world
            c = com.to(v).expand(len(idx), 3)
            dv = (1.0 - s) * torch.einsum("kij,kj->ki", R, torch.cross(w[idx], c, dim=-1))
            new = torch.cat([v[idx, :3] + dv, w[idx] * s], dim=-1)            # the COM's velocity kept
            if self.n_envs > 1:
                e.set_dofs_velocity(new, envs_idx=idx)
            else:
                e.set_dofs_velocity(new.reshape(6))
            self._spin_clamps[idx.to(dev)] += 1

    def _start_at_rest(self) -> dict:
        """Draw starts (``_settle_draw``) until one passes, up to REST_TRIES.

        If none passes, the one with the lowest score is drawn once more (the generator set back to where that draw
        began, so the same start comes out), runs its REST_MAX_S again and is handed over as it is: the reset always
        returns a start.  The report: the starts drawn (``start_tries``, the repeat not counted), each one's time run
        on after SETTLE_S and final sum (``start_tries_s``, ``start_tries_sum_mm``), and for the start handed over its
        time run on (``start_settle_s``), the sum and the largest of its last REST_WINDOWS windows (``start_sum_mm``,
        ``start_window_mm``), every window (``start_win_mm``), whether it passed (``start_still``) and whether it is
        the fallback (``start_fallback``, with the draw it repeats in ``start_redrawn``).
        """
        times, sums, best, rep, blown = [], [], None, {}, []
        k = 0
        while k < REST_TRIES:
            began = self._rng.bit_generator.state
            score, ran, wins = self._settle_draw()
            if wins is None:
                # the simulation blew up in this draw: dropped, the scene put back (``_blew_up``), another drawn
                blown.append(round(ran, 2))
                if len(blown) > REST_TRIES:
                    raise RuntimeError(f"cb_unlock_and_open_door: {len(blown)} starts blew up in a row")
                continue
            k += 1
            times.append(round(ran, 2))
            sums.append(round(sum(wins[-REST_WINDOWS:]) * 1e3, 3))
            if score < 1.0:
                break
            if best is None or score < best[0]:
                best = (score, began, k - 1)
        else:
            self._rng.bit_generator.state = best[1]
            score, ran, wins = self._settle_draw()
            rep["start_redrawn"] = best[2]
        last = wins[-REST_WINDOWS:]
        rep.update({"start_tries": len(times), "start_tries_s": times, "start_tries_sum_mm": sums,
                    "start_settle_s": round(ran, 2), "start_sum_mm": round(sum(last) * 1e3, 3),
                    "start_window_mm": round(max(last, default=0.0) * 1e3, 3),
                    "start_win_mm": [round(w * 1e3, 3) for w in wins], "start_still": bool(score < 1.0),
                    "start_fallback": "start_redrawn" in rep, "start_blown_s": blown})
        return rep

    def _settle_draw(self) -> tuple[float, float, list[float]]:
        """One start (``_draw_start``), then the scene run on with the arm at home until it rests.

        The run on goes in REST_WIN_S windows until the last REST_WINDOWS windows pass (no point of any keychain part
        came more than REST_WINDOW from where it was at its window's start, and their largest motions sum to less than
        REST_SUM), at most REST_MAX_S.  Returns its score (the larger of the last windows' largest over REST_WINDOW
        and their sum over REST_SUM: under 1 passes), how long it ran on (s) and each window's largest motion (m).
        """
        if not self._draw_start():
            return math.inf, 0.0, None
        was = self._chain_verts()
        per = round(REST_SAMPLE_S / SIM_DT)
        wins, ran, score = [], 0.0, math.inf
        while ran < REST_MAX_S - 1e-9:
            moved = 0.0
            for _ in range(round(REST_WIN_S / REST_SAMPLE_S)):
                for i in range(per):
                    self.scene.step()
                    if self._blew_up():
                        return math.inf, ran + (i + 1) * SIM_DT, None
                now = self._chain_verts()
                moved = max(moved, *(float(np.linalg.norm(b - a, axis=1).max()) for a, b in zip(was, now, strict=True)))
            ran += REST_WIN_S
            wins.append(moved)
            was = now
            if len(wins) >= REST_WINDOWS:
                last = wins[-REST_WINDOWS:]
                score = max(max(last) / REST_WINDOW, sum(last) / REST_SUM)
                if score < 1.0:
                    break
        return score, ran, wins

    def _chain_verts(self) -> list[np.ndarray]:
        """Each keychain part's (the ring's and the keys') collision vertices in the world now ((n, 3) arrays)."""
        return [torch.cat([g.get_verts().reshape(-1, 3) for link in e.links for g in link.geoms]).double().cpu().numpy()
                for e in [self.ring.entity] + [p.entity for p in self.keychain.values()]]

    def _draw_start(self) -> bool:
        """One start drawn from the episode's generator.

        The board placed, the ring hung on one of its hooks and the keys threaded round its band; then the arm put at
        home and SETTLE_S of physics, the keys swinging down the ring into their rest under the hook.  False if the
        simulation blew up in it (``_blew_up``).
        """
        r = self._rng
        xy = tuple(v + r.uniform(-BOARD_XY_BAND, BOARD_XY_BAND) for v in BOARD_XY)
        yaw = math.pi + r.uniform(-BOARD_YAW_BAND, BOARD_YAW_BAND)
        self.place(self.board, xy, yaw)
        bp = np.array([xy[0], xy[1], TABLE_Z - self.board.z_lo])
        bR = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        line = hook_polyline()
        self._hook_lines = torch.tensor(
            np.stack([np.column_stack([line[:, 0], np.full(len(line), y), line[:, 1]]) @ bR.T + bp for y in HOOK_YS]),
            dtype=torch.float32, device=self.device)
        hook_y = HOOK_YS[int(r.integers(len(HOOK_YS)))]
        x_r = r.uniform(*RING_X_BAND)
        spin = r.uniform(-math.pi, math.pi)
        order = [str(t) for t in r.permutation(list(self.keychain))]
        sides = [float(s) for s in r.choice((-1.0, 1.0), size=len(order))]
        self._thread(bp, bR, hook_y, x_r, spin, order, sides)
        # the keys swing down the ring and come to rest, the arm held at home
        self._robot_home()
        for _ in range(round(SETTLE_S / SIM_DT)):
            self.scene.step()
            if self._blew_up():
                return False
        return True

    def _blew_up(self) -> bool:
        """Whether the last physics step of a start blew up.

        Genesis flags non-finite constraint forces or accelerations and raises some steps later (the base's
        ``_recover_unstable`` watches the episode's steps, not the start's).  If so the scene is put back as the reset
        left it: the rigid solver to the scene's initial state, as the base does, and the door where the reset placed
        it, its joints at 0.
        """
        # genesis.utils.array_class can only be imported once Genesis is initialised
        from genesis.utils import array_class
        from genesis.utils.misc import qd_to_torch

        rs = self.scene.sim.rigid_solver
        nan = int(array_class.ErrorCode.INVALID_FORCE_NAN) | int(array_class.ErrorCode.INVALID_ACC_NAN)
        if not (qd_to_torch(rs._errno).reshape(-1) & nan).any():
            return False
        for solver, state in zip(self.scene.sim._solvers, self.scene._init_state, strict=True):
            if solver is rs:
                solver.set_state(0, state, None)
        self.door.entity.set_pos(self._door_pose[0])
        self.door.entity.set_quat(self._door_pose[1])
        for j in ("hinge", "knob", "latch", "plug", "deadbolt"):
            self.set_joint_q(self.door, j, 0.0)
        return True

    def _get_info(self, obs) -> dict:
        info = super()._get_info(obs)
        # the episode's start (``_start_at_rest``): its time run on after SETTLE_S, the starts drawn, its last windows'
        # sum and largest window, whether it passed and whether it is the fallback
        rep = getattr(self, "start_report", None) or {}
        dev = self._unstable.device

        def full(v, dtype=torch.float32):
            return torch.full((self._B,), v, dtype=dtype, device=dev)
        info["start_settle_s"] = full(float(rep.get("start_settle_s", 0.0)))
        info["start_tries"] = full(int(rep.get("start_tries", 1)), torch.int32)
        info["start_sum_mm"] = full(float(rep.get("start_sum_mm", 0.0)))
        info["start_window_mm"] = full(float(rep.get("start_window_mm", 0.0)))
        info["start_still"] = full(bool(rep.get("start_still", True)), torch.bool)
        info["start_fallback"] = full(bool(rep.get("start_fallback", False)), torch.bool)
        # the spin limit (``_limit_spin``): the episode's clamps (parts x physics steps) and its largest rate (rad/s)
        info["spin_clamps"] = self._spin_clamps.clone()
        info["spin_peak_rad_s"] = self._spin_peak.clone()
        return info

    def _thread(self, bp, bR, hook_y: float, x_r: float, spin: float, order, sides) -> None:
        """The ring on the bar of the hook at board y hook_y, its plane x_r along the bar and its inner edge
        THREAD_GAP above the bar's top, turned spin in its plane; the keys (tokens in order round the band, each
        with its side) threaded on its band, the row centred on its bottom."""
        ex = np.array([1.0, 0.0, 0.0])
        rx = np.array([0.0, math.cos(spin), math.sin(spin)])
        R_ring = bR @ np.stack([rx, np.cross(ex, rx), ex], axis=1)
        c = bp + bR @ np.array([x_r, hook_y, HOOK_BAR_Z + HOOK_HALF - (RING_R - RING_HALF) + THREAD_GAP])
        _set_pose(self.ring.entity, c, R_ring)
        phis = [0.0]
        for i in range(1, len(order)):
            phis.append(phis[-1] + self._spacing(order[i - 1], sides[i - 1], order[i], sides[i]))
        bottom = -math.pi / 2 - spin - 0.5 * phis[-1]          # the ring frame's angle of straight down, less half
        for tok, s, phi in zip(order, sides, phis):
            p, R = _key_on_band(c, R_ring, KEY_ASSETS[tok], bottom + phi, s)
            _set_pose(self.keychain[tok].entity, p, R)

    def _spacing(self, a: str, sa: float, b: str, sb: float) -> float:
        """The least angle round the band (rad, to 0.25 deg) from key a to the next key b, each threaded radially
        with its side, at which their collision hulls are THREAD_GAP apart (cached)."""
        k = (a, sa, b, sb)
        if k not in self._spacings:
            o, eye = np.zeros(3), np.eye(3)
            pa, Ra = _key_on_band(o, eye, KEY_ASSETS[a], 0.0, sa)

            def apart(d: float) -> bool:
                pb, Rb = _key_on_band(o, eye, KEY_ASSETS[b], d, sb)
                return _apart(self._hulls[a], pa, Ra, self._hulls[b], pb, Rb, THREAD_GAP)

            lo, hi = 0.0, 8.0 * DEG
            while not apart(hi):
                lo, hi = hi, hi + 4.0 * DEG
            while hi - lo > 0.25 * DEG:
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if apart(mid) else (mid, hi)
            self._spacings[k] = hi
        return self._spacings[k]

    # ── state ──
    def knob_diameter(self) -> float:
        """The knob's diameter (m): the default door's doorknob 1, 55 mm."""
        return 0.055

    def knob_point(self) -> torch.Tensor:
        """(B, 3) the point on the spindle axis level with the knob's widest section (world), where flat pads bear."""
        return self._module_point("knob", [0.0, 0.0, KNOB_GRIP_Z["1"]])

    def ring_pose(self):
        """((B, 3), (B, 3, 3)) the keyring's body position and rotation (its axis is the rotation's z)."""
        e = self.ring.entity
        return e.get_pos().reshape(self._B, 3), _quat_mat(e.get_quat().reshape(self._B, 4))

    def _ring_links(self) -> torch.Tensor:
        rp, rR = self.ring_pose()
        return torch.stack([linking_number(rp, rR, p.entity.get_pos().reshape(self._B, 3),
                                           _quat_mat(p.entity.get_quat().reshape(self._B, 4)), KEY_ASSETS[tok])
                            for tok, p in self.keychain.items()], dim=1)

    def keys_on_ring(self) -> torch.Tensor:
        """(B,) every key's ring hole is round the ring's band (linking number +-1)."""
        rp, rR = self.ring_pose()
        ok = torch.ones(self._B, dtype=torch.bool, device=self.device)
        for tok, part in self.keychain.items():
            e = part.entity
            n = linking_number(rp, rR, e.get_pos().reshape(self._B, 3), _quat_mat(e.get_quat().reshape(self._B, 4)),
                               KEY_ASSETS[tok])
            ok &= n.abs() == 1
        return ok

    def ring_on_hook(self) -> torch.Tensor:
        """(B,) a hook of the board runs through the ring: its centre-line crosses the ring's plane nearer the ring's
        centre than the ring's outer radius."""
        rp, rR = self.ring_pose()
        n = rR[..., 2]
        L = self._hook_lines
        d = torch.einsum("hpj,bj->bhp", L, n) - (rp * n).sum(-1)[:, None, None]
        d0, d1 = d[..., :-1], d[..., 1:]
        t = (d0 / torch.where((d0 - d1).abs() > 1e-12, d0 - d1, torch.full_like(d0, 1e-12))).clamp(0.0, 1.0)
        pt = L[None, :, :-1] + t[..., None] * (L[None, :, 1:] - L[None, :, :-1])
        near = (pt - rp[:, None, None]).norm(dim=-1) < RING_OUT_R
        return (((d0 <= 0) != (d1 <= 0)) & near).flatten(1).any(dim=1)

    def _track(self) -> None:
        super()._track()
        self._off_board |= ~self.ring_on_hook() & self.keys_on_ring()
        self._unlocked_by_key |= self.deadbolt_clear() & self.key_inserted()
        self.reach_stage(1, self._off_board)
        self.reach_stage(2, self.key_inserted())
        self.reach_stage(3, self._unlocked_by_key)
        self.reach_stage(4, self._unlocked_by_key & self.latch_clear())
        self.reach_stage(5, self.door_angle() >= OPEN_MIN)

    def _criteria(self) -> dict[str, torch.Tensor]:
        # copies of the episode's flags: a step that ends the episode resets it (zeroing them in place) after the info
        # has taken its criteria
        return {
            "locked_at_start": self.locked_at_start(),
            "keys_off_board": self._off_board.clone(),
            "unlocked_by_key_1": self._unlocked_by_key.clone(),
            "unlocked_then_opened": self._bolt_cleared & ~self._moved_latched,
            "door_opened_5deg": self.door_angle() >= OPEN_MIN,
            "keychain_intact": self.keychain_intact(),
        }

    def _task_obs(self) -> dict[str, torch.Tensor]:
        out = super()._task_obs()
        out["ring_pos"] = self.ring.entity.get_pos().reshape(self._B, 3)
        out["ring_quat"] = self.ring.entity.get_quat().reshape(self._B, 4)
        for tok in ("key2", "key3", "fob"):
            e = self.keychain[tok].entity
            out[f"{tok}_pos"] = e.get_pos().reshape(self._B, 3)
            out[f"{tok}_quat"] = e.get_quat().reshape(self._B, 4)
        out["knob_point"] = self.knob_point()
        return out
