"""ContactBench tasks that start with the part held in hand: three insertions and a placing.

``cb_plug_in_charger``        Plug in charger (website task 23, paper task 22): 4 outlet springs x 5 blocks.
``cb_plug_in_usb``            Plug in USB (27 / 26): 3 slot springs x 4 sticks.
``cb_plug_in_ethernet``       Plug in Ethernet (26 / 25): no variations.
``cb_place_card_into_holder`` Place card into holder (24 / 23): 1 to 3 cards already in the holder.

Held in hand.  Each episode starts with the arm at its home pose and the task's free part pinched between the UMI's
pads (:class:`HeldPartTask`): after the robot's reset the part is put at its grasp, the fingers are set on its faces
and driven START_SQUEEZE_N per finger past them.  That is the initial state, not an attachment: from the first step
the part is held by contact and friction only, and the policy's finger targets set the squeeze.  The pads are the
base's (``_base``, "Gripper."); a pinched part creeps along them under a steady load, and more so once the part
also bears on a socket, which shares the no-slip pass with the pads.

The tests of the result.  The paper's criteria end with a test of the result ("does not noticeably move when
further pushed toward the slot", "can't be withdrawn by a light pull").  ContactBench's scripted policies make it
themselves before they let go, and so does the robot here on the USB stick and the Ethernet plug (the robot's test,
:class:`SocketTask`): once the part is in place, at rest (REST_M for REST_S) and held lightly (its socket taking
under ROBOT_TEST_REF_N against the test's direction), the env notes where it rests; the robot then pushes (or pulls)
it until the socket takes ROBOT_TEST_N or more for ROBOT_TEST_S in all, and until the robot lets go the part must
not move along the test force by ROBOT_TEST_MOVE_M from where it rested (the Ethernet plug: from its seat, and with
no rest first, as ContactBench judges its light pull).  The charger's push is an evaluator's, made after
the robot is done, as a person makes it on the real benchmark: once the block is in place, the robot has let go,
moved away and stopped, and the block has come to rest, an evaluator's fingertip pushes it along the insertion
axis at its centre of mass.  The fingertip moves on at TEST_SPEED and pushes through a spring and a damper (TEST_K,
TEST_C) up to TEST_N, holds TEST_N for TEST_S and lets go over TEST_RAMP_S; TEST_SETTLE_S later the block must not
have moved along the push by TEST_MOVE_M or more.  A touch by the robot cancels it.  An evaluator's force acts on
the part alone, from the state of the last physics step: a USB stick that its jaws' friction held 26 um off its
stop fell 2 mm through it under the 8 N push in the one physics step both jaw contacts dropped out, and a grip that
held the Ethernet plug square by cancelling the moment of the port's last contact forces fed back on the plug and
tipped it out of its latch (in two of three expert runs).  The robot's fingertips and pads push and pull through
the contact solver instead.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from dexsuite.environments.single.contactbench._base import TABLE_Z, Axis, ContactBenchEnv, register_cb_task
from dexsuite.environments.single.contactbench.pick_place import CARD_TIMECONST, box_card, soften
from dexsuite.utils import contactbench as cb
from dexsuite.utils.articulation_utils import quat_rotate_wxyz

DEG = math.pi / 180.0
MM = 1e-3

CONTACT_FREE_N = 0.05        # ContactBench's released_and_clear: robot <-> task objects below this (common.py)
CLEAR_S = 0.5                # s the robot must stay off the task objects and still
STILL_RAD_S = 0.02           # rad/s: every arm joint slower than this counts as stopped
REST_M = 0.02 * MM           # the part counts as at rest once it has stayed within this of where it was
REST_S = 0.5                 # for this long (s): the evaluator tests a part that has come to rest


def _damp_contacts(part, link_prefix: str, ratio: float) -> None:
    """Set the contact damping ratio of a part's geoms on the links whose names start with ``link_prefix`` (a contact
    takes the mean of its two geoms' solref)."""
    for g in part.entity.geoms:
        if g.link.name.startswith(link_prefix):
            sp = g.sol_params.cpu().numpy().copy().reshape(-1)
            sp[1] = ratio
            g.set_sol_params(sp)


def _q2m(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _m2q(R) -> np.ndarray:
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


def _rot(axis, ang) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _np(t) -> np.ndarray:
    return np.asarray(t.detach().cpu() if torch.is_tensor(t) else t, float)


class HeldPartTask(ContactBenchEnv):
    """A task whose part starts pinched between the UMI's pads, with the evaluator's test (module docstring)."""

    START_SQUEEZE_N = 10.0       # N per finger at reset
    HORIZON = 1200               # control steps: the paper's one-minute limit at 20 Hz
    TEST_N = 0.0                 # N, the evaluator's test force (0: the task has no test)
    TEST_SPEED = 0.010           # m/s, the evaluator's hand: it moves on at this speed until it pushes with TEST_N
    TEST_K = 1000.0              # N/m, the hand's stiffness: it pushes with TEST_K x how far it leads the part
    TEST_C = 5.0                 # N.s/m, the hand's damping on the part's speed (0.7 of critical on a 12 g block)
    TEST_S = 0.5                 # s the hand holds TEST_N
    TEST_RAMP_S = 0.25           # s it then takes to let go of the part
    TEST_SETTLE_S = 0.25         # s after the force is gone before the part's position is read
    TEST_MOVE_M = 0.0            # m, the most the part may have moved along the test force for good
    ROBOT_TEST_N = 0.0           # N the socket must take in the robot's own test (0: none; SocketTask)

    MOVED_AWAY_M = 0.040         # ContactBench: the hand at least 40 mm from where it let go

    held = None                  # the held Part (set in _build_scene)
    others: tuple = ()           # the task's other Parts (the robot must let go of all of them)

    # ── the task's grasp and test ──
    def grasp_frame(self):
        """(R_pg, p_pg, width): the gripper axes in the part's body frame (columns: approach, closing, their cross),
        the grasp point in the part's body frame (m) and the part's width between the pads there (m)."""
        raise NotImplementedError

    def in_hand_offset(self) -> tuple[np.ndarray, float]:
        """A random offset of the part in the gripper frame (m) and a turn about the closing axis (rad)."""
        return np.zeros(3), 0.0

    def test_dir(self) -> torch.Tensor:
        """(B, 3) the direction of the evaluator's test force (world)."""
        raise NotImplementedError

    def test_ready(self) -> torch.Tensor:
        """(B,) the part is ready for the evaluator's test (the robot clear of it, the part at rest)."""
        return self.released_and_clear() & self.part_at_rest()

    def part_at_rest(self) -> torch.Tensor:
        """(B,) the held part has stayed within REST_M of one position for REST_S."""
        return self._rest_s >= REST_S

    def test_times(self) -> tuple[float, float, float]:
        """(s) when the evaluator's hand reaches TEST_N on a part that does not move, when it starts to let go, and
        when the part's position is read, from the test's start."""
        rise = self.TEST_N / (self.TEST_K * self.TEST_SPEED)
        return rise, rise + self.TEST_S, rise + self.TEST_S + self.TEST_RAMP_S + self.TEST_SETTLE_S

    # ── the start grasp ──
    def _after_build(self) -> None:
        super()._after_build()
        reset0 = self.robot.reset

        def reset(env_idx=None):
            reset0(env_idx)
            self._grip_part(env_idx)

        self.robot.reset = reset
        g = self.robot.gripper
        self._finger_sign = np.where(_np(g.q_hi) > 0, 1.0, -1.0)
        self._finger_idx = list(range(self.robot.hand_ent.n_dofs))[-int(g.dof):]
        self._tip_reach = None

    def gripper_frame(self):
        """(R, gp, q_c, pad_t): the gripper axes now (world columns: approach, closing, cross), the grasp point,
        and the finger law (the gap between the pad faces = 2 q + q_c - pad_t, q per finger)."""
        hand = self.robot.hand_ent
        left, right = (_np(hand.get_link(n).get_AABB()).reshape(-1, 2, 3)[0] for n in self.robot.gripper.tactile_links)
        lc, rc = left.mean(0), right.mean(0)
        gp = 0.5 * (lc + rc)
        a = gp - _np(self.robot.arm_ctrl._link.get_pos()).reshape(-1, 3)[0]
        a /= np.linalg.norm(a)
        c = rc - lc
        c -= a * float(c @ a)
        c /= np.linalg.norm(c)
        R = np.stack([a, c, np.cross(a, c)], axis=1)
        pad_t = min(float(np.abs((b[1] - b[0]) @ c)) for b in (left, right))
        q = float(np.abs(_np(hand.get_dofs_position()).reshape(-1, hand.n_dofs)[0][self._finger_idx]).mean())
        return R, gp, float(np.linalg.norm(rc - lc)) - 2.0 * q, pad_t

    def tip_reach(self) -> float:
        """How far the fingers reach past the grasp point along the approach (m; the UMI: 35 mm)."""
        if self._tip_reach is None:
            R, gp, _, _ = self.gripper_frame()
            reach = 0.0
            for link in self.robot.hand_ent.links:
                try:
                    box = _np(link.get_AABB()).reshape(-1, 2, 3)[0]
                except Exception:          # a link without collision geometry
                    continue
                corners = np.array([[box[i, 0], box[j, 1], box[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
                reach = max(reach, float(((corners - gp) @ R[:, 0]).max()))
            self._tip_reach = reach
        return self._tip_reach

    def _rows(self, v, n) -> torch.Tensor:
        t = torch.tensor(np.asarray(v, float), dtype=torch.float32, device=self.device).reshape(1, -1).repeat(n, 1)
        return t[0] if self.n_envs <= 1 else t

    def _grip_part(self, envs_idx) -> None:
        """Put the part between the pads at its grasp and close the fingers on it (an initial state)."""
        R, gp, q_c, pad_t = self.gripper_frame()
        R_pg, p_pg, width = self.grasp_frame()
        off, turn = self.in_hand_offset()
        R_gp = _rot([0.0, 1.0, 0.0], turn) @ R_pg.T      # the part's axes in the gripper frame
        n = self._n(envs_idx)
        ent = self.held.entity
        ent.set_pos(self._rows(gp + R @ (off - R_gp @ p_pg), n), envs_idx=envs_idx)
        ent.set_quat(self._rows(_m2q(R @ R_gp), n), envs_idx=envs_idx)
        ent.zero_all_dofs_velocity(envs_idx=envs_idx)
        hand = self.robot.hand_ent
        q_touch = 0.5 * (width - q_c + pad_t)
        kp = float(self.GRIP_KP or 5000.0)
        hand.set_dofs_position(self._rows(self._finger_sign * q_touch, n), self._finger_idx, envs_idx=envs_idx,
                               zero_velocity=True)
        hand.control_dofs_position(self._rows(self._finger_sign * (q_touch - self.START_SQUEEZE_N / kp), n),
                                   self._finger_idx, envs_idx=envs_idx)

    # ── measured state ──
    def part_pose(self, part=None):
        """(B, 3), (B, 4): a part's body position and wxyz quaternion (world); the held part by default."""
        e = (part or self.held).entity
        return e.get_pos().reshape(self._B, 3), e.get_quat().reshape(self._B, 4)

    def part_com(self) -> torch.Tensor:
        """(B, 3) the held part's centre of mass (world)."""
        p, q = self.part_pose()
        return p + quat_rotate_wxyz(q, self._vec(self.held.entity.base_link.inertial_pos))

    def _vec(self, v) -> torch.Tensor:
        return torch.as_tensor(np.asarray(v, float), dtype=torch.float32, device=self.device).reshape(1, 3).expand(
            self._B, 3)

    def touch(self) -> torch.Tensor:
        """(B,) summed contact force between the robot and the task's objects (N)."""
        return sum(self.robot_contact(p) for p in (self.held, *self.others))

    def released_and_clear(self) -> torch.Tensor:
        """(B,) the robot has let go, moved MOVED_AWAY_M from where it let go, and has been off every task object
        and still for CLEAR_S."""
        moved = (self.grasp_point() - self._letgo).norm(dim=-1) >= self.MOVED_AWAY_M
        return (self._clear_s >= CLEAR_S) & (self._still_s >= CLEAR_S) & moved

    def test_passed(self) -> torch.Tensor:
        """(B,) the evaluator's test has run since the robot last touched a task object, and the part held."""
        return self._tested & self._test_ok

    # ── episode state ──
    def _reset_track(self, envs_idx) -> None:
        """Clear the held-part tasks' episode state (call from _reset_task)."""
        if not hasattr(self, "_clear_s"):
            B, dev = self._B, self.device
            self._clear_s, self._still_s = torch.zeros(B, device=dev), torch.zeros(B, device=dev)
            self._letgo = torch.zeros(B, 3, device=dev)
            self._test_t = torch.full((B,), -1.0, device=dev)
            self._test_p0 = torch.zeros(B, 3, device=dev)
            self._test_move = torch.zeros(B, device=dev)
            self._test_v = torch.zeros(B, device=dev)
            self._tested = torch.zeros(B, dtype=torch.bool, device=dev)
            self._test_ok = torch.zeros(B, dtype=torch.bool, device=dev)
            self._rest_p = torch.zeros(B, 3, device=dev)
            self._rest_s = torch.zeros(B, device=dev)
        idx = slice(None) if envs_idx is None else envs_idx
        self._rest_s[idx] = 0.0
        self._clear_s[idx] = 0.0
        self._still_s[idx] = 0.0
        self._test_t[idx] = -1.0
        self._tested[idx] = False
        self._test_ok[idx] = False

    def _track(self) -> None:
        """The robot's contact with the task objects, where it let go, whether the arm is still, and the
        evaluator's test."""
        dt = self.sim_dt
        touching = self.touch() >= CONTACT_FREE_N
        self._letgo = torch.where(touching.reshape(-1, 1), self.grasp_point(), self._letgo)
        self._clear_s = torch.where(touching, torch.zeros_like(self._clear_s), self._clear_s + dt)
        still = self.arm_speed() < STILL_RAD_S
        self._still_s = torch.where(still, self._still_s + dt, torch.zeros_like(self._still_s))
        if self.TEST_N <= 0.0 and self.ROBOT_TEST_N <= 0.0:
            return
        p, _ = self.part_pose()
        moved = (p - self._rest_p).norm(dim=-1) > REST_M
        self._rest_p = torch.where(moved.reshape(-1, 1), p, self._rest_p)
        self._rest_s = torch.where(moved, torch.zeros_like(self._rest_s), self._rest_s + dt)
        if self.TEST_N <= 0.0:
            return
        self._test_t = torch.where(touching, torch.full_like(self._test_t, -1.0), self._test_t)
        self._tested &= ~touching
        start = self.test_ready() & (self._test_t < 0.0) & ~self._tested
        self._test_p0 = torch.where(start.reshape(-1, 1), p, self._test_p0)
        self._test_move = torch.where(start, torch.zeros_like(self._test_move), self._test_move)
        self._test_t = torch.where(start, torch.zeros_like(self._test_t), self._test_t)
        running = self._test_t >= 0.0
        move = ((p - self._test_p0) * self.test_dir()).sum(-1)
        self._test_v = torch.where(running, (move - self._test_move) / dt, torch.zeros_like(self._test_v))
        self._test_move = torch.where(running, move, self._test_move)
        self._test_t = torch.where(running, self._test_t + dt, self._test_t)
        done = running & (self._test_t >= self.test_times()[2])
        self._test_ok = torch.where(done, self._test_move < self.TEST_MOVE_M, self._test_ok)
        self._tested |= done
        self._test_t = torch.where(done, torch.full_like(self._test_t, -1.0), self._test_t)

    def _scene_step_with_robot_hooks(self) -> None:
        if getattr(self, "_cb_built", False) and self.TEST_N > 0.0 and bool((self._test_t >= 0.0).any()):
            # the evaluator's fingertip: it leads the part at TEST_SPEED through TEST_K and TEST_C, up to TEST_N,
            # holds TEST_N for TEST_S and lets go over TEST_RAMP_S
            t = self._test_t
            _, hold, _ = self.test_times()
            lead = self.TEST_SPEED * t.clamp(max=hold) - self._test_move
            cap = self.TEST_N * ((hold + self.TEST_RAMP_S - t) / self.TEST_RAMP_S).clamp(0.0, 1.0)
            push = torch.minimum((self.TEST_K * lead - self.TEST_C * self._test_v).clamp(min=0.0), cap)
            on = ((t >= 0.0) & (t < hold + self.TEST_RAMP_S)).float().reshape(-1, 1)
            f = self.test_dir() * push.reshape(-1, 1) * on
            shape = (self._B, 1, 3) if self.n_envs > 1 else (1, 3)
            link = [self.held.entity.base_link_idx]
            self.scene.rigid_solver.apply_links_external_force(f.reshape(shape), links_idx=link, ref="link_com")
        super()._scene_step_with_robot_hooks()


class SocketTask(HeldPartTask):
    """A plug inserted into a socket fixed on the table: the plug's seated pose in the socket's frame, the insertion
    axis, the checks on the seat, and the robot's own test of it (ROBOT_TEST_N > 0; module docstring)."""

    SEATED_M = 0.5 * MM          # ContactBench's fully_inserted: within 0.5 mm of the seat
    LATERAL_M = 1.0 * MM         # the plug's origin off the seat axis
    TILT_RAD = 3.0 * DEG         # the plug's axis off the seated orientation
    STAY_M = 0.5 * MM            # ContactBench's stays_seated_after_release
    ROBOT_TEST_S = 0.5           # s the socket must take ROBOT_TEST_N or more, the part in place
    ROBOT_TEST_REF_N = 5.0       # N: below this the robot holds the part lightly, and where it rests is noted
    ROBOT_TEST_MOVE_M = 0.0      # m the part may move along the test force from where it rested
    ROBOT_GONE_S = 0.1           # s off every task object that ends the robot's test (a contact lost for a step
                                 # does not)

    socket = None                # the socket Part
    seat_p = np.zeros(3)         # the plug's body origin seated, in the socket frame (m)
    seat_R = np.eye(3)           # the plug's body axes seated, in the socket frame
    insert_local = np.array([0.0, 0.0, -1.0])    # the insertion direction in the socket frame

    def socket_pose(self):
        return self.part_pose(self.socket)

    def seat_pos(self) -> torch.Tensor:
        """(B, 3) where the plug's body origin is when it is seated (world)."""
        p, q = self.socket_pose()
        return p + quat_rotate_wxyz(q, self._vec(self.seat_p))

    def insert_axis(self) -> torch.Tensor:
        """(B, 3) the insertion direction (world)."""
        _, q = self.socket_pose()
        return quat_rotate_wxyz(q, self._vec(self.insert_local))

    def depth_left(self) -> torch.Tensor:
        """(B,) how far the plug's body is from its seat along the insertion axis (m; 0 when seated)."""
        p, _ = self.part_pose()
        return ((self.seat_pos() - p) * self.insert_axis()).sum(-1)

    def seat_error(self):
        """(B,), (B,): the plug's lateral offset from the seat axis (m) and the angle of its insertion axis from the
        socket's (rad)."""
        p, q = self.part_pose()
        ax = self.insert_axis()
        d = self.seat_pos() - p
        lat = (d - ax * (d * ax).sum(-1, keepdim=True)).norm(dim=-1)
        ax_plug = quat_rotate_wxyz(q, self._vec(self.seat_R.T @ self.insert_local))
        return lat, torch.acos((ax_plug * ax).sum(-1).clamp(-1.0, 1.0))

    def fully_inserted(self) -> torch.Tensor:
        lat, tilt = self.seat_error()
        return (self.depth_left() <= self.SEATED_M) & (lat <= self.LATERAL_M) & (tilt <= self.TILT_RAD)

    def test_dir(self) -> torch.Tensor:
        return self.insert_axis()

    def test_in_place(self) -> torch.Tensor:
        """(B,) the part counts as in place for the robot's test: fully inserted."""
        return self.fully_inserted()

    def test_origin(self) -> torch.Tensor | None:
        """(B, 3) the fixed point the robot's test measures the part's motion from (world), or None: from where the
        part rested under the light hold."""
        return None

    def test_ready(self) -> torch.Tensor:
        return super().test_ready() & self.fully_inserted()

    def socket_force(self) -> torch.Tensor:
        """(B, 3) the socket's contact force on the held part in the last physics step (N, world)."""
        e = self.held.entity
        c = e.get_contacts(with_entity=self.socket.entity)
        if not c or "force_a" not in c:
            return torch.zeros(self._B, 3, device=self.device)
        B, dev = self._B, self.device
        ga = torch.as_tensor(c["geom_a"], device=dev).reshape(B, -1)
        mine = ((ga >= e.geom_start) & (ga < e.geom_end)).unsqueeze(-1)
        f = torch.where(mine, torch.as_tensor(c["force_a"], device=dev).reshape(B, -1, 3),
                        torch.as_tensor(c["force_b"], device=dev).reshape(B, -1, 3))
        if "valid_mask" in c:
            f = f * torch.as_tensor(c["valid_mask"], device=dev).reshape(B, -1, 1)
        return f.sum(dim=1)

    def robot_test_passed(self) -> torch.Tensor:
        """(B,) the robot made the test and the part held: its socket took ROBOT_TEST_N or more against the test's
        direction for ROBOT_TEST_S in all with the part in place (test_in_place), and the part moved less than
        ROBOT_TEST_MOVE_M along it from where it rested before (or from test_origin), until the robot let go (the
        robot's last test)."""
        return self._rt_done & self._rt_ok

    def place_socket(self, xy, yaw: float, tilt=np.eye(3), envs_idx=None) -> None:
        """Stand the socket on the table at (x, y), turned by yaw about the vertical after ``tilt`` (its frame's
        rotation before the yaw), its lowest point on the table top."""
        R = _rot([0.0, 0.0, 1.0], yaw) @ tilt
        lo = float((R @ self._socket_corners.T)[2].min())
        n = self._n(envs_idx)
        self.socket.entity.set_pos(self._rows([xy[0], xy[1], TABLE_Z - lo], n), envs_idx=envs_idx)
        self.socket.entity.set_quat(self._rows(_m2q(R), n), envs_idx=envs_idx)

    def _after_build(self) -> None:
        super()._after_build()
        # the socket's collision box in its own frame (built at the identity pose)
        p0 = _np(self.socket.entity.get_pos()).reshape(-1, 3)[0]
        box = _np(self.socket.entity.get_AABB()).reshape(-1, 2, 3)[0] - p0
        self._socket_corners = np.array([[box[i, 0], box[j, 1], box[k, 2]] for i in (0, 1) for j in (0, 1)
                                         for k in (0, 1)])

    def _reset_seat_track(self, envs_idx) -> None:
        if not hasattr(self, "_depth_letgo"):
            B, dev = self._B, self.device
            self._depth_letgo = torch.zeros(B, device=dev)
            self._rt_ref = torch.zeros(B, 3, device=dev)        # where the part rested before the robot's test
            self._rt_s, self._rt_move = torch.zeros(B, device=dev), torch.zeros(B, device=dev)
            self._rt_has_ref, self._rt_on, self._rt_done, self._rt_ok = (
                torch.zeros(B, dtype=torch.bool, device=dev) for _ in range(4))
        idx = slice(None) if envs_idx is None else envs_idx
        self._depth_letgo[idx] = 0.0
        self._rt_s[idx] = 0.0
        self._rt_move[idx] = 0.0
        for t in (self._rt_has_ref, self._rt_on, self._rt_done, self._rt_ok):
            t[idx] = False

    def _track(self) -> None:
        super()._track()
        touching = self._clear_s <= 0.0
        self._depth_letgo = torch.where(touching, self.depth_left(), self._depth_letgo)
        if self.ROBOT_TEST_N > 0.0:
            self._track_robot_test(touching)

    def _track_robot_test(self, touching: torch.Tensor) -> None:
        """The robot's test, every physics step: the part's rest pose under a light hold (or test_origin), the
        socket's resistance to the test force and the part's motion along it from that pose, judged when the robot
        lets go."""
        seated = self.test_in_place()
        u = self.test_dir()
        if bool((touching & (seated | self._rt_on)).any()):
            r = -(self.socket_force() * u).sum(-1)              # the socket's resistance to the test force (N)
        else:
            r = torch.zeros(self._B, device=self.device)
        p, _ = self.part_pose()
        origin = self.test_origin()
        if origin is None:
            rest = touching & seated & ~self._rt_on & (r < self.ROBOT_TEST_REF_N) & self.part_at_rest()
            self._rt_ref = torch.where(rest.reshape(-1, 1), p, self._rt_ref)
            self._rt_has_ref |= rest
        else:
            self._rt_ref = origin
            self._rt_has_ref |= touching & seated
        move = ((p - self._rt_ref) * u).sum(-1)
        start = touching & seated & self._rt_has_ref & ~self._rt_on & (r >= self.ROBOT_TEST_REF_N)
        self._rt_on |= start
        self._rt_s = torch.where(start, torch.zeros_like(self._rt_s), self._rt_s)
        self._rt_move = torch.where(start, move, torch.where(self._rt_on, torch.maximum(self._rt_move, move),
                                                             self._rt_move))
        held = self._rt_on & touching & seated & (r >= self.ROBOT_TEST_N)
        self._rt_s = torch.where(held, self._rt_s + self.sim_dt, self._rt_s)
        gone = self._clear_s >= self.ROBOT_GONE_S
        made = self._rt_on & gone & (self._rt_s >= self.ROBOT_TEST_S)
        self._rt_ok = torch.where(made, self._rt_move < self.ROBOT_TEST_MOVE_M, self._rt_ok)
        self._rt_done |= made
        self._rt_on &= ~gone
        self._rt_has_ref &= ~gone

    def stays_seated(self) -> torch.Tensor:
        """(B,) the plug has not moved out by STAY_M since the robot let go of it."""
        return (self.depth_left() - self._depth_letgo) < self.STAY_M


# ── Plug in charger ─────────────────────────────────────────────────────────────────────────────────────────────
SPRING = Axis("Insertion force", {"f0p4": "f0p4", "f0p7": "f0p7", "f0p85": "f0p85", "f1": "f1"}, "f0p4",
              {"f0p4": "0.4mm", "f0p7": "0.7mm", "f0p85": "0.85mm", "f1": "1mm indent spring"})
BLOCKS = Axis("Object geometry", {f"block{n}": n for n in range(1, 6)}, "block1",
              {f"block{n}": f"Charging block {n}" for n in range(1, 6)})

TABLE_XY = (0.50, 0.0)           # m, the centre of the paper's 0.15 m start square on the table
XY_BAND = 0.075                  # m, uniform in x and y: the paper's 0.15 m square
YAW_BAND = 20.0 * DEG            # ContactBench's seeded starts: +-20 deg
TIP_CLEAR = 4.0 * MM             # the fingertips above the lowest face they may touch
# the grasp on each block (CAD, in the outlet's seat frame): the width across the pads and the lowest face the pads
# may touch (block 2: its straight walls start 0.5 mm above the face plate; block 3: the brick on its 1 mm plateau;
# block 4: above its 3 mm flange, which is 3 mm wider than the body)
BLOCK_GRASP = {1: (0.035, 0.0225), 2: (0.028, 0.0230), 3: (0.035, 0.0235), 4: (0.022, 0.0255), 5: (0.0425, 0.0225)}
# ContactBench's block masses: the suite plug's 60 g (kit block 3) scaled by printed volume (plug_in_charger_blocks.py;
# block 5 by the same rule).  The kit's print estimates (5-18 g) leave a pinched block's contact weight to its own
# light body, and Genesis's friction then creeps (module docstring of the expert helper).
BLOCK_MASS_KG = {1: 0.0434, 2: 0.0223, 3: 0.0600, 4: 0.0121, 5: 0.0637}
#: the damping ratio of the outlet pads' contacts, as for the USB slot's jaws (USB_JAW_DAMPRATIO).  CONDITIONING: at
#: ratio 1, block 4 (12 g), held by the pads 0.07 mm off its stop, lost both pad contacts for one step under the
#: evaluator's push (25 N each the step before; 8 N along the axis) and fell 2.5 mm, through the 2 mm face plate
OUTLET_PAD_DAMPRATIO = 5.0
#: CONDITIONING, block 3: the outlet pads' contact pairs with block 3's blades.  The pads touch only the inserted
#: block's blades, and a contact takes the mean of its two geoms' sol params (Genesis, collider/contact.py): the pads'
#: geoms at BLOCK3_PAD_DAMPRATIO against the blades' 1 give a pad-blade contact a damping ratio of 5 (the other
#: blocks': 3), its time constant at Genesis's 4 ms floor (2 x dt) and its impedance at the kit's 0.99.  Why
#: (dropouts): Genesis's multi-contact points on block 3's blades (prong 1 is four convex pieces, about 17 points on
#: its pad; prong 0 one piece, 4 or 5) share the pad's force at almost no penetration; when the deepest point's overlap
#: reaches zero, the next step's detection finds no contact, the pad springs 0.1 to 0.24 mm into the blade within that
#: step and its return kicks the block: at ratio 3, on f0p7, the evaluator's push moved the seated block 0.3 mm or more
#: in 3 runs of 40 (seeds 100-139).  At ratio 5 the contact's correction keeps its damping and has (3 / 5)^2 of its
#: stiffness, and the pad's return no longer kicks the seated block.  The deviation: seated, the blades sink 15 to
#: 56 um into the pads (ratio 3: 3 to 14 um); the kit's holding probe (60 g) settles them 0.9445 to 0.9617 of their
#: indent open, against its check's 1 +- 0.02, while its rail probe stays in tolerance and the pull-out rises 7 to 9 %,
#: toward the model
BLOCK3_PAD_DAMPRATIO = 9.0


@register_cb_task
class PlugInCharger(SocketTask):
    """Plug in charger: insert the charging block held in hand fully into the outlet, let go and move away.

    Name tokens: the outlet's printed spring ``f0p4`` (default) ``f0p7`` ``f0p85`` ``f1`` (its indent, mm) and the
    charging block ``block1`` (default) ``block2`` ``block3`` ``block4`` ``block5``:
    ``cb_plug_in_charger-f0p85-block3``.  Every block fits every outlet (20 variants).

    The outlet (``cb.variant("outlet", ...)``) stands on the table in the paper's 0.15 m square, turned up to 20 deg
    from the home grasp's closing axis lying along its slots' line.  The block starts pinched across the faces that
    are parallel to its blades, prongs down, the fingertips 4 mm above its lowest face, with an in-hand offset of up
    to 2 mm and a turn of up to 3 deg.  The outlet's sprung pads (its printed spring) open as the blades go in; the
    block seats on its prong base (block 2: on its ground pin).  Checks (ContactBench's): ``fully_inserted`` (within
    0.5 mm of the seat), ``no_motion_when_pushed`` (the evaluator's 8 N push toward the outlet moves it less than
    0.3 mm), ``stays_seated_after_release`` and ``released_and_clear``.
    """

    TASK = "plug_in_charger"
    NAME = "Plug in charger"
    WEB_ID, PAPER_ID = "23", "22"
    SKILLS = ("Insertion and Alignment",)
    SUCCESS_CRITERION = ("The charger is fully inserted into the outlet, such that it does not noticeably move when "
                         "further pushed toward the outlet. The robot movement stops after terminating the insertion "
                         "motion, moving away from, and breaking contact with the task objects.")
    AXES = (SPRING, BLOCKS)
    STAGES = ("prongs in the slots", "fully inserted", "released and clear", "held when pushed")
    TEST_N = 8.0                 # ContactBench's push test: the outlet's reaction up to 8 N
    TEST_MOVE_M = 0.3 * MM       # ContactBench: the block gains less than 0.3 mm
    YAW0 = -math.pi / 2          # the outlet's y (its slots' line) along the home grasp's closing axis

    def _build_scene(self) -> None:
        self.outlet_v = cb.variant("outlet", self.value("Insertion force"))
        self.socket = self.outlet = self.add_part(self.outlet_v, pos=(*TABLE_XY, 0.0))
        self.block_n = int(self.value("Object geometry"))
        self.block_v = cb.variant(f"charging_block_{self.block_n}")
        self.held = self.add_part(self.block_v, pos=(TABLE_XY[0], 0.3, 0.05), fixed=False)
        self.others = (self.outlet,)
        info = self.outlet_v.entry["info"]
        self.seat = info["seats"][f"charging_block_{self.block_n}"]
        self.face_z = float(info["face_z"])
        self.seat_R = _q2m(self.seat["quat_wxyz"])
        self.seat_p = np.asarray(self.seat["body_pos_seat"], float)
        self.travel = float(self.seat["travel_mm"]) * MM
        self.slot_x = float(np.mean([s["center"][0] for s in info["slots"].values()]))

    def _after_build(self) -> None:
        super()._after_build()
        self.held.entity.set_mass(BLOCK_MASS_KG[self.block_n])
        _damp_contacts(self.outlet, "pad", BLOCK3_PAD_DAMPRATIO if self.block_n == 3 else OUTLET_PAD_DAMPRATIO)

    def grasp_frame(self):
        width, face = BLOCK_GRASP[self.block_n]
        # the gripper's axes in the outlet frame: approach down, closing along the slots' line (y), cross along x
        G = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        gp = np.array([self.slot_x, 0.0, face + TIP_CLEAR + self.tip_reach()])
        return self.seat_R.T @ G, self.seat_R.T @ (gp - self.seat_p), width

    def in_hand_offset(self):
        r = self._rng
        return np.array([r.uniform(-1.5, 1.5), 0.0, r.uniform(-2.0, 2.0)]) * MM, r.uniform(-3.0, 3.0) * DEG

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        dx, dy = r.uniform(-XY_BAND, XY_BAND, 2)
        self.place_socket((TABLE_XY[0] + dx, TABLE_XY[1] + dy), self.YAW0 + r.uniform(-YAW_BAND, YAW_BAND),
                          envs_idx=envs_idx)
        for j in ("pad_wide", "pad_narrow"):
            self.set_joint_q(self.outlet, j, 0.0, envs_idx)
        self._reset_track(envs_idx)
        self._reset_seat_track(envs_idx)

    def _track(self) -> None:
        super()._track()
        inserted = self.fully_inserted()
        # the prong tips start 4 mm above the face plate when the block is at ContactBench's approach pose
        self.reach_stage(1, self.depth_left() <= self.travel - 5.0 * MM)
        self.reach_stage(2, inserted)
        self.reach_stage(3, inserted & self.released_and_clear())
        self.reach_stage(4, self.test_passed())

    def _criteria(self) -> dict[str, torch.Tensor]:
        return {
            "fully_inserted": self.fully_inserted(),
            "no_motion_when_pushed": self.test_passed(),
            "stays_seated_after_release": self.stays_seated(),
            "released_and_clear": self.released_and_clear(),
        }

    def _task_obs(self) -> dict[str, torch.Tensor]:
        p, q = self.part_pose()
        op, oq = self.socket_pose()
        return {"block_pos": p, "block_quat": q, "outlet_pos": op, "outlet_quat": oq, "seat_pos": self.seat_pos(),
                "depth_left": self.depth_left().reshape(self._B, 1)}


# ── Plug in USB ─────────────────────────────────────────────────────────────────────────────────────────────────
USB_SPRING = Axis("Insertion force", {"f0p2": "f0p2", "f0p4": "f0p4", "f0p6": "f0p6"}, "f0p2",
                  {"f0p2": "0.2mm", "f0p4": "0.4mm", "f0p6": "0.6mm indent spring"})
STICKS = Axis("Object geometry", {f"stick{n}": n for n in range(1, 5)}, "stick1",
              {f"stick{n}": f"USB stick {n}" for n in range(1, 5)})

STICK_MASS_KG = 0.015            # ContactBench's conditioning mass on every stick (the kit's usb_slot.py: a free stick
                                 # needs it, or it sinks into the 66 N/mm jaws instead of opening them)
STICK_WIDTH = {1: 0.010, 2: 0.013, 3: 0.010, 4: 0.005}    # m across the pads: the stick's thin axis (CAD)
USB_TIP_CLEAR = 2.5 * MM         # ContactBench: the pad tips 2.5 mm above the slot's face once the stick is seated
#: the damping ratio of the slot jaws' contacts, as the kit's Ethernet latch conditions its lips (LATCH_DAMPRATIO 3; a
#: contact takes the mean of its two geoms' solref, so the jaws' geoms carry 5 against the stick's 1).  CONDITIONING:
#: at ratio 1, a stick that slides along the jaws loses both jaw contacts for a step now and then (a light contact's
#: penetration falls under GJK's tolerance); a seated stick that the jaws hold 10-30 um off its stop then falls freely
#: under the evaluator's push, 1.4 mm in that one step (5.3 N on 15 g: 0.68 m/s), through its stop, and jams
USB_JAW_DAMPRATIO = 5.0


@register_cb_task
class PlugInUsb(SocketTask):
    """Plug in USB: insert the USB stick held in hand fully into the USB slot, let go and move away.

    Name tokens: the slot's printed spring ``f0p2`` (default) ``f0p4`` ``f0p6`` (its jaws' indent, mm) and the stick
    ``stick1`` (default) ``stick2`` ``stick3`` ``stick4``: ``cb_plug_in_usb-f0p4-stick3``.  Every stick fits every
    slot (12 variants).

    The slot (``cb.variant("usb_slot", ...)``) stands mouth up on the table in the paper's 0.15 m square, turned up
    to 20 deg from the home grasp's closing axis lying across its mouth.  The stick starts pinched across its thin
    axis, plug down and keyed to the slot, the fingertips where ContactBench puts them (2.5 mm above the slot's face
    once seated), with an in-hand offset of up to 1.5 mm and a turn of up to 3 deg.  The plug has 0.175 mm of play
    per side in the mouth; the slot's two sprung jaws (its printed spring) clamp its narrow sides.  Every stick
    carries ContactBench's 15 g conditioning mass.  Checks (ContactBench's): ``fully_inserted`` (within 0.5 mm of
    the seat), ``no_motion_when_pushed`` (the robot's push test, as ContactBench's policy makes it before it lets go:
    seated, at rest and pressed lightly, then pushed toward the slot until the slot takes 6 N or more for 0.5 s, the
    stick gains less than 0.3 mm), ``stays_seated_after_release`` and ``released_and_clear``.
    """

    TASK = "plug_in_usb"
    NAME = "Plug in USB"
    WEB_ID, PAPER_ID = "27", "26"
    SKILLS = ("Insertion and Alignment",)
    SUCCESS_CRITERION = ("The USB stick is fully inserted into the slot, such that it does not noticeably move when "
                         "further pushed toward the slot. The robot movement stops after terminating the insertion "
                         "motion, moving away from, and breaking contact with the task objects.")
    AXES = (USB_SPRING, STICKS)
    STAGES = ("plug in the mouth", "fully inserted", "held when pushed", "released and clear")
    ROBOT_TEST_N = 6.0           # ContactBench's push test: the slot's reaction at least 6 N (its policy pushes 8 N)
    ROBOT_TEST_MOVE_M = 0.3 * MM     # ContactBench: the stick gains less than 0.3 mm
    STAY_M = 0.3 * MM            # ContactBench's stays_seated_after_release
    YAW0 = -math.pi / 2          # the slot's y (across the mouth) along the home grasp's closing axis

    def _build_scene(self) -> None:
        self.slot_v = cb.variant("usb_slot", self.value("Insertion force"))
        self.socket = self.slot = self.add_part(self.slot_v, pos=(*TABLE_XY, 0.0))
        self.stick_n = int(self.value("Object geometry"))
        self.held = self.add_part(cb.variant(f"usb_stick_{self.stick_n}"), pos=(TABLE_XY[0], 0.3, 0.05), fixed=False)
        self.others = (self.slot,)
        info = self.slot_v.entry["info"]
        seat = info["seats"][f"usb_stick_{self.stick_n}"]
        self.seat_p = np.asarray(seat["seat"]["body_pos"], float)
        self.seat_R = _q2m(seat["seat"]["quat_wxyz"])
        self.insert_local = np.asarray(info["insert_axis"], float)
        self.travel = float(seat["approach"]["body_pos"][2] - seat["seat"]["body_pos"][2])
        self.top_z = float(info["top_z"])

    def _after_build(self) -> None:
        super()._after_build()
        self.held.entity.set_mass(STICK_MASS_KG)
        _damp_contacts(self.slot, "jaw", USB_JAW_DAMPRATIO)

    def grasp_frame(self):
        # the gripper's axes in the slot frame: approach down, closing across the mouth (y), cross along the jaws (x)
        G = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        gp = np.array([0.0, 0.0, self.top_z + USB_TIP_CLEAR + self.tip_reach()])
        return self.seat_R.T @ G, self.seat_R.T @ (gp - self.seat_p), STICK_WIDTH[self.stick_n]

    def in_hand_offset(self):
        r = self._rng
        # along the approach at most 1 mm toward the fingertips: stick 1's body gives the pads 3.8 mm
        return np.array([r.uniform(-1.5, 1.0), 0.0, r.uniform(-1.5, 1.5)]) * MM, r.uniform(-3.0, 3.0) * DEG

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        dx, dy = r.uniform(-XY_BAND, XY_BAND, 2)
        self.place_socket((TABLE_XY[0] + dx, TABLE_XY[1] + dy), self.YAW0 + r.uniform(-YAW_BAND, YAW_BAND),
                          envs_idx=envs_idx)
        for j in ("jaw_right", "jaw_left"):
            self.set_joint_q(self.slot, j, 0.0, envs_idx)
        self._reset_track(envs_idx)
        self._reset_seat_track(envs_idx)

    def _track(self) -> None:
        super()._track()
        inserted = self.fully_inserted()
        # the plug's tip starts 2 mm above the mouth at ContactBench's approach pose; 1 mm in, it is past the top wall
        self.reach_stage(1, self.depth_left() <= self.travel - 3.0 * MM)
        self.reach_stage(2, inserted)
        self.reach_stage(3, self.robot_test_passed())
        self.reach_stage(4, inserted & self.robot_test_passed() & self.released_and_clear())

    def _criteria(self) -> dict[str, torch.Tensor]:
        return {
            "fully_inserted": self.fully_inserted(),
            "no_motion_when_pushed": self.robot_test_passed(),
            "stays_seated_after_release": self.stays_seated(),
            "released_and_clear": self.released_and_clear(),
        }

    def _task_obs(self) -> dict[str, torch.Tensor]:
        p, q = self.part_pose()
        sp, sq = self.socket_pose()
        return {"stick_pos": p, "stick_quat": q, "slot_pos": sp, "slot_quat": sq, "seat_pos": self.seat_pos(),
                "depth_left": self.depth_left().reshape(self._B, 1)}


# ── Plug in Ethernet ────────────────────────────────────────────────────────────────────────────────────────────
ETH_PORT = 5                     # ContactBench's port: the one farthest from its camera (kit x = +30 mm)
ETH_TILT = _rot([1.0, 0.0, 0.0], math.pi / 2)    # the shell on its side, ports up: the kit's y up, its z toward -y
ETH_WIDTH = 0.011                # m, the plug's rear block across the pads (CAD)
ETH_TIP_CLEAR = 2.0 * MM         # ContactBench: the pad tips 2 mm above the shell's face once the plug is seated
ETH_APPROACH = 3.0 * MM          # the nose this far above the mouth at the approach pose
HOME_M = 0.3 * MM                # ContactBench's fully_inserted: within 0.3 mm of the seat
LATCHED_M = 1.2 * MM             # ContactBench's stays_latched_after_release: within 1.2 mm (the latch's play: 0.85 mm)
LATCH_PRESSED_RAD = 12.0 * DEG   # ContactBench's latch_engaged: the tab pressed at least this far on the way in (the
                                 # lips need 15.2 deg)
LATCH_REST_RAD = 8.0 * DEG       # and back below this (it rests at 5.0 deg seated, 3.9 deg on the catch)


@register_cb_task
class PlugInEthernet(SocketTask):
    """Plug in Ethernet: insert the Ethernet plug held in hand into the socket until its latch catches, let go and
    move away.

    No variations (``cb_plug_in_ethernet``).  The kit's 5-port shell (``cb.variant("ethernet_plug_and_slot")``, an
    insert in every port) lies on its side with its ports up in the paper's 0.15 m square, its long axis turned up
    to 20 deg from the home grasp's closing axis; the plug goes into port 5, as in ContactBench.  The plug (15 g, the
    kit's conditioning mass) starts pinched on its rear block's flanks, nose down, clear of its latch tab, the
    fingertips where ContactBench puts them (2 mm above the shell's face once seated), with an in-hand offset of up
    to 1.5 mm and a turn of up to 3 deg.  The nose has 0.5 mm of play per side in the port; the printed tab (a
    hinge on the tab's estimated stiffness) is pressed by the port's lips on the way in and springs back behind them
    0.85 mm before the seat.  The light pull is the robot's, as ContactBench's policy makes it through its pads
    before it lets go, and it is judged as ContactBench judges it (``appendix_tasks/plug_in_ethernet.py``, lines
    520-522 and 552): once the plug has been home, the latch must take 6 N or more for 0.5 s in all while the robot
    pulls, and the plug must rise less than 1.5 mm from its seat.  There is no rest first and no bound on where the
    plug is while the pull counts, other than that rise.
    Checks (ContactBench's): ``fully_inserted`` (it went within 0.3 mm of the seat and is within the latch's 1.2 mm
    of play), ``latch_engaged`` (the tab was pressed past 12 deg and is back below 8 deg), ``light_pull_held``,
    ``stays_latched_after_release`` and ``released_and_clear``.
    """

    TASK = "plug_in_ethernet"
    NAME = "Plug in Ethernet"
    WEB_ID, PAPER_ID = "26", "25"
    SKILLS = ("Insertion and Alignment",)
    SUCCESS_CRITERION = ("The Ethernet plug is fully inserted into the socket with its latch engaged, such that the "
                         "plug can’t be withdrawn by a light pull. The robot movement stops after terminating the "
                         "insertion motion, moving away from, and breaking contact with the task objects.")
    STAGES = ("nose in the port", "latched", "held when pulled", "released and clear")
    ROBOT_TEST_N = 6.0           # ContactBench's light pull: the latch takes at least 6 N for 0.5 s (its pull: 10 N)
    ROBOT_TEST_MOVE_M = 1.5 * MM     # ContactBench: the plug rises less than 1.5 mm (the latch's play: 0.85 mm)
    SEATED_M = LATCHED_M
    STAY_M = LATCHED_M
    YAW0 = 0.0                   # the shell's long axis along the home grasp's closing axis

    def _build_scene(self) -> None:
        self.eth_v = v = cb.variant("ethernet_plug_and_slot")
        self.socket = self.slot = self.add_part(v, pos=(*TABLE_XY, 0.0), role="slot")
        self.held = self.plug = self.add_part(v, pos=(TABLE_XY[0], 0.3, 0.05), fixed=False, role="plug")
        self.others = (self.slot,)
        info = v.entry["info"]
        self.seat_p = np.asarray(info["seat_plug_pos"][str(ETH_PORT)], float)
        self.insert_local = np.asarray(info["insert_dir"], float)
        self.mouth = np.asarray(info["mouth_points"][ETH_PORT - 1], float)
        self.travel = float(info["seat_depth_m"]) + ETH_APPROACH

    def grasp_frame(self):
        # the gripper's axes in the slot frame: approach into the port (-y), closing along the shell's long axis (x)
        G = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        gp = np.array([self.seat_p[0], self.mouth[1] + ETH_TIP_CLEAR + self.tip_reach(), self.seat_p[2]])
        return G, gp - self.seat_p, ETH_WIDTH

    def in_hand_offset(self):
        r = self._rng
        return np.array([r.uniform(-1.5, 1.0), 0.0, r.uniform(-1.5, 1.5)]) * MM, r.uniform(-3.0, 3.0) * DEG

    def test_dir(self) -> torch.Tensor:
        return -self.insert_axis()

    def test_in_place(self) -> torch.Tensor:
        return self._home & (self.depth_left() < self.ROBOT_TEST_MOVE_M)

    def test_origin(self) -> torch.Tensor:
        return self.seat_pos()

    def tab(self) -> torch.Tensor:
        """(B,) the latch tab's angle (rad; positive presses it toward the plug's body)."""
        return self.joint_q(self.held, "tab")

    def fully_inserted(self) -> torch.Tensor:
        return self._home & super().fully_inserted()

    def latch_engaged(self) -> torch.Tensor:
        return (self._tab_max >= LATCH_PRESSED_RAD) & (self.tab() < LATCH_REST_RAD) & self.fully_inserted()

    def seat_checks(self) -> torch.Tensor:
        """(B, 3) fully_inserted, latch_engaged and stays_latched_after_release as they are now."""
        return torch.stack([self.fully_inserted(), self.latch_engaged(),
                            self.stays_seated() & (self.tab() < LATCH_REST_RAD)], dim=-1)

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        dx, dy = r.uniform(-XY_BAND, XY_BAND, 2)
        self.place_socket((TABLE_XY[0] + dx, TABLE_XY[1] + dy), self.YAW0 + r.uniform(-YAW_BAND, YAW_BAND),
                          tilt=ETH_TILT, envs_idx=envs_idx)
        self.set_joint_q(self.held, "tab", 0.0, envs_idx)
        if not hasattr(self, "_home"):
            self._home = torch.zeros(self._B, dtype=torch.bool, device=self.device)
            self._tab_max = torch.zeros(self._B, device=self.device)
        idx = slice(None) if envs_idx is None else envs_idx
        self._home[idx] = False
        self._tab_max[idx] = 0.0
        self._reset_track(envs_idx)
        self._reset_seat_track(envs_idx)

    def _track(self) -> None:
        super()._track()
        d = self.depth_left()
        self._home |= d <= HOME_M
        self._tab_max = torch.maximum(self._tab_max, self.tab())
        self.reach_stage(1, d <= self.travel - ETH_APPROACH - 1.0 * MM)
        self.reach_stage(2, self.latch_engaged())
        self.reach_stage(3, self.robot_test_passed())
        self.reach_stage(4, self.latch_engaged() & self.robot_test_passed() & self.released_and_clear())

    def _criteria(self) -> dict[str, torch.Tensor]:
        seat = self.seat_checks()
        return {
            "fully_inserted": seat[:, 0],
            "latch_engaged": seat[:, 1],
            "light_pull_held": self.robot_test_passed(),
            "stays_latched_after_release": seat[:, 2],
            "released_and_clear": self.released_and_clear(),
        }

    def _task_obs(self) -> dict[str, torch.Tensor]:
        p, q = self.part_pose()
        sp, sq = self.socket_pose()
        return {"plug_pos": p, "plug_quat": q, "tab_angle": self.tab().reshape(self._B, 1), "slot_pos": sp,
                "slot_quat": sq, "seat_pos": self.seat_pos(), "depth_left": self.depth_left().reshape(self._B, 1)}


# ── Place card into holder ──────────────────────────────────────────────────────────────────────────────────────
DECK = Axis("Number of objects", {"n1": 1, "n2": 2, "n3": 3}, "n3", {"n1": "1 card", "n2": "2 cards", "n3": "3 cards"})

CARD_T, CARD_H, CARD_L = 0.0012, 0.055, 0.085    # m, the kit card (its body frame: x length, y height, z thickness)
HOLDER_FLOOR = -0.0165           # m, the slot floor's top in the kit holder's body frame (its collision hull)
HOLDER_SLOT = 0.0070             # m, the slot's half width between its side walls (14 mm)
HOLDER_END = 0.04324             # m, the end walls' inner faces (86.5 mm: 0.75 mm of play per card end)
HOLDER_POST = 0.0185             # m, the top of the brackets' posts at the slot's ends (the deck leans on their corner)
HOLDER_YAW0 = math.pi / 2        # the slot along the world's y axis, the deck's front card facing the robot
DECK_LEAN = 12.0 * DEG           # ContactBench's deck: the cards lean 12 deg, tops toward the holder's -y
DECK_GAP = 0.00005               # m between neighbouring cards' faces at reset (ContactBench: 0.01 mm; at 0.5 mm the
                                 # three-card deck leaned 1.5 deg further onto its posts in its first second, at
                                 # 0.05 mm 0.44 deg)
DECK_LIFT = 0.00002              # m, the cards' bottoms over the floor and the rear card off the posts (ContactBench)
CARD_TIP_BELOW_TOP = 0.005       # m, the pad tips below the held card's top edge (ContactBench)
CARD_SLOT_TOL = 0.0003           # ContactBench's card_in_holder: the bottom corners inside the walls, 0.3 mm tolerance,
CARD_FLOOR_TOL = 0.0005          # the lowest point within 0.5 mm of the floor,
CARD_LEAN_TOL = 3.0 * DEG        # the lean within 3 deg of the front card's,
CARD_FACE_TOL = 0.0006           # the face within 0.6 mm of the front card's,
CARD_STILL_M_S = 0.002           # and the corners slower than 2 mm/s (a 0.1 s running mean: Genesis's resting
                                 # contacts jitter for single steps)
CARD_SPEED_TAU = 0.1             # s, the running mean's time constant
DECK_MOVE_M = 0.003              # ContactBench's existing_cards_remain: each card moved less than 3 mm
DECK_TURN_RAD = 3.0 * DEG        # and turned less than 3 deg
#: the damping ratio of the deck cards' contacts (a contact takes the mean of its two geoms' solref: 3 between deck
#: cards, 2 on the holder and on the new card).  CONDITIONING: at ratio 1 the deck rocked on its posts with nothing
#: touching it, at its first steps or seconds later: in 18 runs of the expert on two- and three-card decks, the front
#: card ended 0.6 to 1.0 deg past its laid-out lean in 7, and in 1 the whole deck slumped back onto the posts by 2.5 deg
#: within 4 s, its bottoms sliding out (the front card's 1.9 mm, which left the new card no room); at 3 the front card
#: rests within 0.5 deg of its laid-out lean in 10 of 10 runs, and a deck left alone for 14 s does not move
DECK_DAMPRATIO = 3.0


def deck_layout(i: int) -> tuple[np.ndarray, np.ndarray]:
    """(centre, axes) of the i-th card from the back of ContactBench's deck in the holder's body frame (closed form):
    leaning DECK_LEAN, bottoms DECK_LIFT over the floor, the rear card's back face DECK_LIFT off the -y posts' top
    corner, faces DECK_GAP apart.  The axes' columns are the card's length, its height (up the lean) and its normal
    (toward the holder's -y)."""
    c, s = math.cos(DECK_LEAN), math.sin(DECK_LEAN)
    z = HOLDER_FLOOR + DECK_LIFT + CARD_T / 2 * s + CARD_H / 2 * c
    y0 = -HOLDER_SLOT + (HOLDER_POST - z) * s / c + (CARD_T / 2 + DECK_LIFT) / c
    return np.array([0.0, y0 + i * (CARD_T + DECK_GAP) / c, z]), np.array([[1.0, 0.0, 0.0], [0.0, -s, -c],
                                                                              [0.0, c, -s]])


def _qmat(q: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) rotation matrices of (B, 4) wxyz quaternions."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


_CORNERS = torch.tensor([[sx * CARD_L / 2, sy * CARD_H / 2, sz * CARD_T / 2] for sx in (-1, 1) for sy in (-1, 1)
                         for sz in (-1, 1)])


@register_cb_task
class PlaceCardIntoHolder(HeldPartTask):
    """Place card into holder: put the card held in hand into the card holder in front of the cards already in it,
    let go and move away.

    Name tokens: the number of cards already in the holder (the website's "Number of objects", which ContactBench
    does not enumerate; its simulation uses three): ``n1`` ``n2`` ``n3`` (default): ``cb_place_card_into_holder-n2``.
    With three, the floor in front of the deck has 1.9 mm left for the new card (1.2 mm thick, leaning 12 deg).

    The kit card holder stands on the table in the paper's 0.15 m square, its slot turned up to 20 deg from the
    world's y axis.  Its cards stand in the slot as ContactBench lays its deck out (``deck_layout``): parallel,
    leaning 12 deg away from the robot, their bottoms on the floor, the rear card on the posts' top corner.  The new
    card starts pinched on its faces near its top edge, upright (pad tips 5 mm below the edge, as in ContactBench),
    with an in-hand offset of up to 5 mm along it and 1.5 mm up or down, and a turn of up to 3 deg in its plane.
    Checks (ContactBench's): ``card_in_holder`` (the new card's bottom corners inside the slot, its lowest point on
    the floor, its lean within 3 deg of the front card's, its face on the front card's within 0.6 mm, still),
    ``existing_cards_remain`` (each card moved less than 3 mm and turned less than 3 deg, still in the slot on the
    floor, still), ``released_and_clear`` (the hand 50 mm from where it let go) and ``robot_stopped``.
    """

    TASK = "place_card_into_holder"
    NAME = "Place card into holder"
    WEB_ID, PAPER_ID = "24", "23"
    SKILLS = ("Placing under Constraints",)
    SUCCESS_CRITERION = ("The robot movement stops after placing the card in the card holder, with existing cards "
                         "remaining in the card holder. The robot should not remain in contact with the task objects.")
    AXES = (DECK,)
    STAGES = ("card in the slot", "card in the holder", "released and clear")
    MOVED_AWAY_M = 0.050         # ContactBench's card rows: the hand 50 mm from where it let go
    GRIP_SETTLE_S = 1.5          # s of physics at reset after the grip, the robot held (_settle_grip)

    def _build_scene(self) -> None:
        self.holder = self.add_part(cb.variant("card_holder"), pos=(*TABLE_XY, 0.0))
        n = int(self.value("Number of objects"))
        self.deck = [self.add_part(box_card(), pos=(0.3 + 0.1 * i, -0.6, 0.01), fixed=False) for i in range(n)]
        self.held = self.card = self.add_part(box_card(), pos=(TABLE_XY[0], 0.3, 0.05), fixed=False)
        self.others = (self.holder, *self.deck)

    def _after_build(self) -> None:
        super()._after_build()
        for c in (*self.deck, self.card):
            soften(c, CARD_TIMECONST)
        for c in self.deck:
            _damp_contacts(c, "", DECK_DAMPRATIO)
        self._deck_p0 = torch.zeros(self._B, len(self.deck), 3, device=self.device)
        self._deck_n0 = torch.zeros(self._B, len(self.deck), 3, device=self.device)
        self._lag = torch.zeros(self._B, len(self.deck) + 1, 8, 3, device=self.device)    # corners' running means

    def grasp_frame(self):
        # the gripper's axes in the card's frame: approach down from its top edge (-y), closing along its normal (z),
        # cross along its length (-x)
        G = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        return G, np.array([0.0, CARD_H / 2 - CARD_TIP_BELOW_TOP + self.tip_reach(), 0.0]), CARD_T

    def in_hand_offset(self):
        r = self._rng
        return np.array([r.uniform(-1.5, 1.5), 0.0, r.uniform(-5.0, 5.0)]) * MM, r.uniform(-3.0, 3.0) * DEG

    def _grip_part(self, envs_idx) -> None:
        super()._grip_part(envs_idx)
        if self.GRIP_SETTLE_S > 0 and (envs_idx is None or self.n_envs <= 1):
            self._settle_grip()

    def _settle_grip(self) -> None:
        """GRIP_SETTLE_S of physics at reset, the robot held as the reset leaves it (the arm's target its home pose,
        the fingers squeezing the new card), so that the episode starts with the deck and the card at rest.  The -y
        posts' top edge is a 1 mm round in 15 deg facets, 0.19 mm behind the corner the deck is laid on: the rear card
        falls back 0.33 deg onto it and the cards in front follow (the three-card deck's front card moved 1.6 mm in the
        first 0.05 s and rocked for 1.5 s); the pinch takes the new card's weight (it slipped 0.1 mm in the first
        0.05 s).  The episode's references (the deck's start poses, the cards' running means, the held-part timers,
        the wrist force peaks, the stages) are taken after it.  A reset of some envs of a batch skips it (stepping the
        scene would run the others')."""
        arm_to, self._arm_to = getattr(self, "_arm_to", None), None   # the arm's target stays where the reset put it
        for _ in range(int(round(self.GRIP_SETTLE_S / self.sim_dt))):
            self._scene_step_with_robot_hooks()
        self._arm_to = arm_to
        for i, card in enumerate(self.deck):
            p, q = self.part_pose(card)
            self._deck_p0[:, i] = p
            self._deck_n0[:, i] = _qmat(q)[:, :, 2]
        for i, part in enumerate((*self.deck, self.card)):
            self._lag[:, i] = self.corners_world(part)
        self._reset_track(None)
        self._peak_force[:] = 0.0
        self._peak_raw[:] = 0.0
        self._wrist_buf[:] = 0.0
        self._stage[:] = 0

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        dx, dy = r.uniform(-XY_BAND, XY_BAND, 2)
        yaw = HOLDER_YAW0 + r.uniform(-YAW_BAND, YAW_BAND)
        xy = (TABLE_XY[0] + dx, TABLE_XY[1] + dy)
        self.place(self.holder, xy, yaw, envs_idx=envs_idx)
        Rh = _rot([0.0, 0.0, 1.0], yaw)
        ph = np.array([xy[0], xy[1], TABLE_Z - self.holder.z_lo])
        n = self._n(envs_idx)
        for i, card in enumerate(self.deck):
            c, R = deck_layout(i)
            card.entity.set_pos(self._rows(ph + Rh @ c, n), envs_idx=envs_idx)
            card.entity.set_quat(self._rows(_m2q(Rh @ R), n), envs_idx=envs_idx)
            card.entity.zero_all_dofs_velocity(envs_idx=envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        for i, card in enumerate(self.deck):
            p, q = self.part_pose(card)
            self._deck_p0[idx, i] = p[idx]
            self._deck_n0[idx, i] = _qmat(q)[idx, :, 2]
        for i, part in enumerate((*self.deck, self.card)):
            self._lag[idx, i] = self.corners_world(part)[idx]
        self._reset_track(envs_idx)

    # ── measured state ──
    def in_holder(self, part):
        """(B, 8, 3) the card's corners in the holder's frame, (B, 3, 3) its axes there."""
        ph, qh = self.part_pose(self.holder)
        p, q = self.part_pose(part)
        Rh = _qmat(qh)
        R = torch.einsum("bji,bjk->bik", Rh, _qmat(q))
        c = torch.einsum("bji,bj->bi", Rh, p - ph)
        return c.unsqueeze(1) + torch.einsum("bij,kj->bki", R, _CORNERS.to(p)), R

    def floor_gap(self, part) -> torch.Tensor:
        """(B,) the card's lowest point above the slot's floor (m)."""
        corners, _ = self.in_holder(part)
        return corners[..., 2].min(dim=1).values - HOLDER_FLOOR

    def bottom_corners(self, part) -> torch.Tensor:
        """(B, 4, 3) the card's four lowest corners in the holder's frame."""
        corners, _ = self.in_holder(part)
        low = corners[..., 2].argsort(dim=1)[:, :4]
        return torch.gather(corners, 1, low.unsqueeze(-1).expand(-1, -1, 3))

    def in_slot(self, part) -> torch.Tensor:
        """(B,) the card's bottom corners inside the slot's walls and its lowest point on the floor."""
        bottom = self.bottom_corners(part)
        inside = ((bottom[..., 0].abs() <= HOLDER_END + CARD_SLOT_TOL)
                  & (bottom[..., 1].abs() <= HOLDER_SLOT + CARD_SLOT_TOL)).all(dim=1)
        return inside & (self.floor_gap(part).abs() <= CARD_FLOOR_TOL)

    def corners_world(self, part) -> torch.Tensor:
        """(B, 8, 3) the card's corners (world)."""
        p, q = self.part_pose(part)
        return p.unsqueeze(1) + torch.einsum("bij,kj->bki", _qmat(q), _CORNERS.to(p))

    def card_speed(self, part) -> torch.Tensor:
        """(B,) the card's drift: its fastest corner's lag behind that corner's running mean over CARD_SPEED_TAU,
        per CARD_SPEED_TAU (m/s; a steady motion's speed, a resting card's jitter left out)."""
        i = ([*self.deck, self.card]).index(part)
        return (self.corners_world(part) - self._lag[:, i]).norm(dim=-1).max(dim=1).values / CARD_SPEED_TAU

    def card_in_holder(self) -> torch.Tensor:
        front = self.deck[-1]
        _, R = self.in_holder(self.card)
        _, Rf = self.in_holder(front)
        ph, qh = self.part_pose(self.holder)
        Rh = _qmat(qh)
        n_f = Rf[:, :, 2] * torch.sign(Rf[:, 1, 2]).reshape(-1, 1)       # the front card's normal toward +y
        lean = torch.acos((R[:, :, 2] * Rf[:, :, 2]).sum(-1).abs().clamp(max=1.0))
        c = torch.einsum("bji,bj->bi", Rh, self.part_pose(self.card)[0] - self.part_pose(front)[0])
        gap = (c * n_f).sum(-1) - CARD_T
        return (self.in_slot(self.card) & (lean < CARD_LEAN_TOL) & (gap.abs() < CARD_FACE_TOL)
                & (self.card_speed(self.card) < CARD_STILL_M_S))

    def existing_cards_remain(self) -> torch.Tensor:
        ok = torch.ones(self._B, dtype=torch.bool, device=self.device)
        for i, card in enumerate(self.deck):
            p, q = self.part_pose(card)
            moved = (p - self._deck_p0[:, i]).norm(dim=-1)
            turn = torch.acos((_qmat(q)[:, :, 2] * self._deck_n0[:, i]).sum(-1).abs().clamp(max=1.0))
            ok &= ((moved < DECK_MOVE_M) & (turn < DECK_TURN_RAD) & self.in_slot(card)
                   & (self.card_speed(card) < CARD_STILL_M_S))
        return ok

    def _track(self) -> None:
        super()._track()
        now = torch.stack([self.corners_world(p) for p in (*self.deck, self.card)], dim=1)
        self._lag += (now - self._lag) * (self.sim_dt / CARD_SPEED_TAU)
        bottom = self.bottom_corners(self.card)
        over = ((bottom[..., 0].abs() <= HOLDER_END) & (bottom[..., 1].abs() <= HOLDER_SLOT)).all(dim=1)
        self.reach_stage(1, over & (bottom[..., 2].min(dim=1).values < HOLDER_POST))
        placed = self.card_in_holder() & self.existing_cards_remain()
        self.reach_stage(2, placed)
        self.reach_stage(3, placed & self.released_and_clear())

    def _criteria(self) -> dict[str, torch.Tensor]:
        return {
            "card_in_holder": self.card_in_holder(),
            "existing_cards_remain": self.existing_cards_remain(),
            "released_and_clear": self.released_and_clear(),
            "robot_stopped": self._still_s >= CLEAR_S,
        }

    def _task_obs(self) -> dict[str, torch.Tensor]:
        p, q = self.part_pose()
        hp, hq = self.part_pose(self.holder)
        out = {"card_pos": p, "card_quat": q, "holder_pos": hp, "holder_quat": hq}
        for i, card in enumerate(self.deck):
            out[f"deck{i}_pos"], out[f"deck{i}_quat"] = self.part_pose(card)
        return out
