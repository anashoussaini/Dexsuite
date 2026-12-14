"""Shared tools of the ContactBench scripted experts.

An expert drives a ``cb_*`` task through its normal action interface (the ``osc_pose_abs_quat`` arm controller and
the gripper's ``joint_position`` controller), so its episodes are ordinary demonstrations.  It plans in terms of the
GRASP POINT (the point between the fingertip pads, ``obs["state"]["other"]["grasp_point"]``) and a gripper
orientation given by two world directions: the APPROACH (from the wrist to the grasp point) and the CLOSING axis
(from one pad to the other).  :class:`Pilot` turns that into wrist targets.

Like ContactBench's experts, every command is closed on the measured state of the task (joint angles, poses), and
on the measured contact force on the gripper (what a wrist force/torque sensor reads):

* :meth:`Pilot.reach` waits until the grasp point has arrived and integrates the arm's remaining tracking error
  (the IK settles a few mm off its target) into ``Pilot.trim``;
* :meth:`Pilot.close` closes slowly and stops at a set squeeze per finger;
* :meth:`Pilot.give` yields along the directions in which the held part cannot move (admittance), so a position-
  controlled arm does not push a jointed part along its constraint (tens of N for a millimetre).

The arm controller's ``max_joint_step`` is 0.15 rad per control step: the IK is seeded at the measured joints, so it
must cover the PD's lag as well as the motion, and at 0.05 the arm fell 50 mm behind a 30 deg/s lever sweep.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


def make_env(task: str, *, gripper: str = "umi", control_hz: int = 20, render: bool = False, n_envs: int = 1,
             cameras=None, modalities=("rgb",), arm: dict | None = None):
    """A task with the expert's controllers: absolute wrist poses (osc_pose_abs_quat) and raw finger targets.
    ``arm``: settings of the arm controller to change for this expert (e.g. per-joint posture costs)."""
    import dexsuite as ds

    arm = ds.options.ControllerOptions(name="osc_pose_abs_quat", config={
        "normalized": False, "clip": False, "lin_range": [1.5, 1.0, 1.0], "mink_substeps": 12,
        "position_cost": 8.0, "orientation_cost": 6.0, "posture_cost": 0.02, "damping_cost": 0.004,
        "max_joint_step": 0.15, "pos_tol": 0.0005, "rot_tol": 0.001, **(arm or {})})
    grip = ds.options.ControllerOptions(name="joint_position", config={"normalized": False, "clip": False})
    robot = ds.options.RobotOptions(type_of_robot="single", visualize_tcp=False, single=ds.options.ArmOptions(
        manipulator="franka", gripper=gripper, manipulator_controller=arm, gripper_controller=grip))
    return ds.make(task, robot=robot, sim=ds.options.SimOptions(control_hz=control_hz, n_envs=n_envs),
                   render_mode=("human" if render else None), cameras=cameras, modalities=modalities)


# ── rotations (wxyz) ─────────────────────────────────────────────────────────────────────────────────────────────
def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R) -> np.ndarray:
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


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_inv(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]]) / float(np.dot(q, q))


def axis_angle(axis, ang) -> np.ndarray:
    """Rotation matrix about a unit axis."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def smooth(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def np1(t) -> np.ndarray:
    return np.asarray(t.detach().cpu() if torch.is_tensor(t) else t, float).reshape(-1)


# info fields a verdict copies under "start" when the task reports them: the bin tasks' start-at-rest report
# (``BinTask.START_REST``; no other task has them)
START_INFO = {"start_settle_s": float, "start_tries": int, "start_sum_mm": float, "start_window_mm": float,
              "start_fallback": bool, "start_still": bool}


# ── the pilot ────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Pilot:
    """Wrist targets for a grasp point and a gripper orientation (approach, closing axis), and gripper commands."""

    env: object
    approach_w: np.ndarray = field(init=False)     # approach axis in the wrist frame
    closing_w: np.ndarray = field(init=False)      # closing axis in the wrist frame
    grasp_w: np.ndarray = field(init=False)        # grasp point in the wrist frame
    origin_p: np.ndarray = field(init=False)
    origin_q: np.ndarray = field(init=False)
    bias: np.ndarray = field(init=False)           # grasp-target offset from give() (admittance)
    trim: np.ndarray = field(init=False)           # grasp-target offset from reach() (the arm's tracking error)

    def __post_init__(self):
        self.calibrate()

    def _wrist(self):
        link = self.env.robot.arm_ctrl._link
        return np1(link.get_pos()), np1(link.get_quat())

    def _pads(self):
        hand = self.env.robot.hand_ent
        names = self.env.robot.gripper.tactile_links
        return [np1(hand.get_link(n).get_AABB()).reshape(2, 3).mean(0) for n in names]

    def calibrate(self) -> None:
        """Read the wrist, the pads and the controller's origin (call right after reset)."""
        p, q = self._wrist()
        R = quat_to_mat(q)
        left, right = self._pads()
        gp = 0.5 * (left + right)
        self.grasp_w = R.T @ (gp - p)
        self.approach_w = unit(self.grasp_w)
        self.closing_w = unit(R.T @ (right - left))
        self.closing_w = unit(self.closing_w - self.approach_w * float(self.closing_w @ self.approach_w))
        self.origin_p, self.origin_q = p, q
        self.bias = np.zeros(3)
        self.trim = np.zeros(3)
        self.last_q = q
        # how far the fingers reach beyond the grasp point along the approach (UMI: 35 mm; the pads are 66 mm long)
        a_world = R @ self.approach_w
        reach = 0.0
        for link in self.env.robot.hand_ent.links:
            try:
                box = np1(link.get_AABB()).reshape(2, 3)
            except Exception:          # a link without collision geometry
                continue
            corners = np.array([[box[i, 0], box[j, 1], box[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            reach = max(reach, float(((corners - gp) @ a_world).max()))
        self.tip_reach = reach
        # finger drive -> pad gap: pad-centre separation = 2 q + c (q per finger, measured here), the face gap is
        # that minus the pad thickness t
        g = self.env.robot.gripper
        q_now = np.abs(np1(self.env.robot.hand_ent.get_dofs_position())[-int(g.dof):]).mean()
        sep = float(np.linalg.norm(right - left))
        thick = []
        for name in g.tactile_links:
            box = np1(self.env.robot.hand_ent.get_link(name).get_AABB()).reshape(2, 3)
            thick.append(float(np.abs((box[1] - box[0]) @ (R @ self.closing_w))))
        self.pad_t = min(thick)
        self.q_c = sep - 2 * q_now
        self.q_max = float(np1(g.q_hi).max())
        self.max_gap = 2 * self.q_max + self.q_c - self.pad_t

    def quat_for(self, approach, closing) -> np.ndarray:
        """Wrist quaternion that points the approach axis along ``approach`` and the closing axis along ``closing``
        (projected perpendicular to the approach)."""
        a = unit(approach)
        c = unit(np.asarray(closing, float) - a * float(np.dot(closing, a)))
        Rw = np.stack([self.approach_w, self.closing_w, np.cross(self.approach_w, self.closing_w)], axis=1)
        Rt = np.stack([a, c, np.cross(a, c)], axis=1)
        return mat_to_quat(Rt @ Rw.T)

    def wrist_for(self, grasp_pos, quat) -> np.ndarray:
        return np.asarray(grasp_pos, float) - quat_to_mat(quat) @ self.grasp_w

    def action(self, grasp_pos, quat, gap: float) -> torch.Tensor:
        """The env action putting the grasp point at ``grasp_pos`` with wrist orientation ``quat`` and the fingers
        commanded to a gap of ``gap`` metres (0 = closed: the drive squeezes with the task's grip force)."""
        self.last_p, self.last_q = np.asarray(grasp_pos, float), np.asarray(quat, float)
        wp = self.wrist_for(self.last_p + self.bias + self.trim, quat)
        dp = wp - self.origin_p
        dq = quat_mul(quat, quat_inv(self.origin_q))
        g = self.env.robot.gripper
        lo, hi = np1(g.q_lo), np1(g.q_hi)
        # gap <= 0: drive to fully closed, so the fingers squeeze with the task's grip force
        half = 0.0 if gap <= 0 else min(self.q_max, max(0.0, (gap + self.pad_t - self.q_c) / 2))
        q = np.array([half if hi[i] > 0 else -half for i in range(len(lo))])
        a = np.concatenate([dp, dq, q]).astype(np.float32)
        return torch.as_tensor(a)

    def move(self, p0, p1, q, gap, seconds: float):
        """Interpolate the grasp-point target from p0 to p1 (smoothstep) over ``seconds``, then wait until the
        measured grasp point arrives (the arm lags its target)."""
        n = max(1, int(seconds / self.env.control_dt))
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        for k in range(n):
            yield self.action(p0 + (p1 - p0) * smooth((k + 1) / n), q, gap)
        yield from self.reach(p1, q, gap)

    def reach(self, p, q, gap, tol: float = 0.0007, rot_tol: float = 0.5 * math.pi / 180, timeout: float = 4.0,
              settle: int = 4, ki: float = 0.15):
        """Hold the target until the measured grasp point is within ``tol`` of ``p`` and the wrist within ``rot_tol``
        of ``q`` for ``settle`` steps in a row (or ``timeout`` s).  The arm settles a millimetre or two off its
        command; in free space the remaining error is integrated into ``trim`` (gain ``ki`` per step), so the pads
        end on the target.  (Closing on an arm that is still moving, or off its target, pinches the object off the
        target and the arm then pushes it, tens of N, to finish the move.)"""
        ok = 0
        p = np.asarray(p, float)
        for _ in range(int(timeout / self.env.control_dt)):
            yield self.action(p, q, gap)
            e = self.grasp_now() - p - self.bias
            if np.linalg.norm(e) < 0.004 and np.linalg.norm(self.hand_force()) < 0.5:
                self.trim = self.trim - ki * e
            ok = ok + 1 if (np.linalg.norm(e) < tol and self.rot_err(q) < rot_tol) else 0
            if ok >= settle:
                return

    def rot_err(self, q) -> float:
        """Angle (rad) between the measured wrist orientation and ``q``."""
        d = quat_mul(np.asarray(q, float), quat_inv(self._wrist()[1]))
        return 2.0 * math.acos(min(1.0, abs(float(d[0]))))

    def close(self, p, q, gap_from: float, speed: float = 0.03, squeeze: float | None = None, hold: float = 0.3,
              give=None):
        """Close the fingers from ``gap_from`` at ``speed`` m/s of gap (slowly, so the pads meet the object without
        a knock) at a fixed grasp target, then hold for ``hold`` s.  ``squeeze``: stop closing once both pads are on
        the object and squeeze it with that many N per finger (default: close fully, the drive's force cap).  The
        gap command reached is left in ``self.grip_gap``.  ``give``: directions to yield along (see :meth:`give`),
        by default all three (the pads centre themselves on the object and the arm does not push it)."""
        dirs = np.eye(3) if give is None else give
        dt = self.env.control_dt
        n = max(1, int(gap_from / speed / dt))
        g, held = gap_from, None
        for k in range(n + max(1, int(hold / dt))):
            if held is None:
                g = max(0.0, gap_from - speed * dt * (k + 1))
                if squeeze is not None and min(self.pad_forces()) > 0.5:   # both pads on the object
                    held = g = self.squeeze_gap(squeeze, self.gap_now())
            yield self.action(p, q, g)
            self.give(dirs)
        self.grip_gap = g

    def hold(self, p, q, gap, seconds: float):
        for _ in range(max(1, int(seconds / self.env.control_dt))):
            yield self.action(p, q, gap)

    def hand_force(self) -> np.ndarray:
        """Net contact force on the gripper (world, N): what a wrist force/torque sensor reads."""
        f = self.env.robot.hand_ent.get_links_net_contact_force()
        return np1(f).reshape(-1, 3).sum(0)

    def give(self, dirs, ref=None, gain=1e-5, limit: float = 0.006) -> np.ndarray:
        """Admittance: move the grasp target along each unit direction in ``dirs`` with the measured contact force
        on the gripper less ``ref`` (the force wanted along that direction, N; default 0), ``gain`` m/N per step
        (one value or one per direction), the offset capped at ``limit`` m.  The arm then stops pushing where the
        task needs no force (or pushes with ``ref``).  Returns the force read."""
        f = self.hand_force()
        ref = [0.0] * len(dirs) if ref is None else ref
        gains = [gain] * len(dirs) if np.isscalar(gain) else gain
        for d, r, g in zip(dirs, ref, gains):
            d = unit(d)
            self.bias = self.bias + g * (float(f @ d) - r) * d
        n = float(np.linalg.norm(self.bias))
        if n > limit:
            self.bias *= limit / n
        return f

    @staticmethod
    def arc_dirs(axis, center, p) -> list:
        """The two directions a point turning about ``axis`` through ``center`` does not move along (the axis and
        the radius): the directions to yield along while turning a jointed part."""
        a = unit(axis)
        r = np.asarray(p, float) - np.asarray(center, float)
        r = r - a * float(r @ a)
        return [a, unit(r)] if np.linalg.norm(r) > 1e-6 else [a]

    def pad_forces(self) -> list:
        """Contact force magnitude on each pad (N)."""
        hand = self.env.robot.hand_ent
        f = np1(hand.get_links_net_contact_force()).reshape(-1, 3)
        idx = {l.name: i for i, l in enumerate(hand.links)}
        return [float(np.linalg.norm(f[idx[n]])) for n in self.env.robot.gripper.tactile_links]

    def finger_q(self) -> np.ndarray:
        g = self.env.robot.gripper
        return np.abs(np1(self.env.robot.hand_ent.get_dofs_position())[-int(g.dof):])

    def gap_now(self) -> float:
        """The measured gap between the pad faces (m)."""
        return 2.0 * float(self.finger_q().mean()) + self.q_c - self.pad_t

    def squeeze_gap(self, newtons: float, held_gap: float) -> float:
        """The gap command that squeezes an object held at ``held_gap`` (the pads' gap on it) with ``newtons`` per
        finger: the finger drive is a spring (the task's GRIP_KP) to its target, capped at the task's GRIP_FORCE."""
        kp = float(getattr(self.env, "GRIP_KP", None) or 4000.0)
        return max(1e-4, held_gap - 2.0 * newtons / kp)

    def grasp_now(self) -> np.ndarray:
        left, right = self._pads()
        return 0.5 * (left + right)


@dataclass
class Episode:
    """Run an expert policy on a task and write its verdict."""

    task: str
    seed: int = 0
    out: Path | None = None

    def run(self, policy, env=None, max_steps: int | None = None, on_step=None) -> dict:
        env = env or make_env(self.task)
        obs, info = env.reset(seed=self.seed)
        pilot = Pilot(env)
        t0 = time.time()
        steps, success, info = 0, False, {}
        horizon = max_steps or env.horizon
        gen = policy(env, pilot)
        for steps in range(1, horizon + 1):
            try:
                action = next(gen)
            except StopIteration:            # the policy has ended: this step took no action
                steps -= 1
                break
            obs, _, term, trunc, info = env.step(action)
            if on_step is not None:
                on_step(env, obs, info, steps)
            if bool(np1(info["success"]).any()):
                success = True
                break
            if bool(np1(term).any()) or bool(np1(trunc).any()):
                break
        verdict = {
            "task": env.task_name, "seed": self.seed, "success": success, "steps": steps,
            "sim_time_s": steps * env.control_dt, "wall_s": round(time.time() - t0, 1),
            "criteria": {k: bool(np1(v)[0]) for k, v in info.get("criteria", {}).items()},
            "progress": float(np1(info.get("progress", [0]))[0]),
            "peak_wrist_force_N": round(float(np1(info.get("peak_wrist_force_N", [0]))[0]), 2),
            "peak_wrist_force_raw_N": round(float(np1(info.get("peak_wrist_force_raw_N", [0]))[0]), 2),
        }
        start = {}
        for key, kind in START_INFO.items():
            if key in info:
                v = float(np1(info[key])[0])
                start[key[len("start_"):]] = round(v, 3) if kind is float else kind(v)
        if start:
            verdict["start"] = start
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / f"{env.task_name}_seed{self.seed}.json").write_text(json.dumps(verdict, indent=2))
        return verdict
