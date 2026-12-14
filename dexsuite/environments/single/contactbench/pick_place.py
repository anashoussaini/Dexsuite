"""ContactBench pick-and-place tasks: 01, 04, 05, 06, 09, 25 and C02 (see each class's docstring)."""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import genesis as gs
import numpy as np
import torch

from dexsuite.environments.single.contactbench._base import (
    _CACHE, KEYRING_SUBSTEPS, TABLE_Z, Axis, ContactBenchEnv, register_cb_task, yaw_quat)
from dexsuite.utils import contactbench as cb

DEG = math.pi / 180.0
CONTACT_FREE_N = 0.05        # N: ContactBench's "not in contact" (appendix_tasks/common.py CONTACT_FREE_N)
STILL_S = 1.0                # s: ContactBench's final "still" window for released_and_clear
STOP_SPEED = 0.001           # m/s: ContactBench's robot_stopped (TCP speed < 1 mm/s)
STOP_WINDOW_S = 0.25         # s over which the TCP speed is averaged (ContactBench: 10 frames at 60 fps)
SAMPLE_DT = 0.01             # s between contact samples (ContactBench logs its probes at 60 fps)


def R_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """wxyz quaternion of a 3x3 rotation matrix."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * math.sqrt(1.0 + t)
        q = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        v = [0.0, 0.0, 0.0]
        v[i] = 0.25 * s
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        q = ((R[k, j] - R[j, k]) / s, *v)
    n = math.sqrt(sum(c * c for c in q))
    return tuple(float(c) / n for c in q)


def derived_variant(asset: str, tag: str, edit) -> cb.Variant:
    """A kit asset with its MJCF changed by ``edit(root)`` (the parsed root element; meshdir is made absolute), as
    a new file ``<cache>/<asset>_<tag>/<asset>.xml``.  The kit's own files are not touched."""
    v = cb.variant(asset)
    src = Path(v.file()).resolve()
    root = ET.parse(src).getroot()
    comp = root.find("compiler")
    comp.set("meshdir", str((src.parent / comp.get("meshdir", "")).resolve()))
    edit(root)
    out = _CACHE / f"{src.parent.name}_{tag}" / src.name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    ET.ElementTree(root).write(tmp)
    os.replace(tmp, out)
    role = next(iter(v.entry["files"]))
    return cb.Variant(v.asset, v.name, v.kind, {**v.entry, "files": {role: str(out)}})


def quat_to_R(q: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) rotation matrices of (B, 4) wxyz quaternions."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1).reshape(*q.shape[:-1], 3, 3)


class PickPlaceTask(ContactBenchEnv):
    """Shared parts of the pick-and-place tasks: free kit parts on the table, a contact table read once per sample
    (robot links, fingers, parts), and ContactBench's ending checks (released and clear, robot stopped)."""

    HORIZON = 1200               # control steps: the paper's one-minute limit at 20 Hz
    GRIP_KP, GRIP_FORCE = 5000.0, 15.0
    # contact capacity: nested thin shells and stacked plates touch at many points at once (Genesis' default,
    # 150 pairs and an 8x broad phase, overflows with three nested cups)
    MAX_COLLISION_PAIRS = 400
    BROAD_PHASE = 24
    BOX_BOX_DETECTION = False    # Genesis's box-box contact routine for pairs of box geoms (GJK otherwise)

    def __init__(self, *, robot, cameras, sim, render_mode: str | None = None, variant: str = "",
                 seed: int | None = None, **scene_kw):
        # the base's rigid options (GJK, joint limits, 2 dt time constant, its no-slip pass) with room for more contacts
        n_envs = int(sim.n_envs)
        scene_kw.setdefault("rigid_options", gs.options.RigidOptions(
            enable_joint_limit=True, use_gjk_collision=True, constraint_timeconst=2.0 * self.SIM_DT,
            batch_dofs_info=bool(self.BATCH_DOFS_INFO and n_envs > 1), noslip_iterations=int(self.NOSLIP_ITERATIONS),
            max_collision_pairs=self.MAX_COLLISION_PAIRS, multiplier_collision_broad_phase=self.BROAD_PHASE,
            box_box_detection=self.BOX_BOX_DETECTION))
        super().__init__(robot=robot, cameras=cameras, sim=sim, render_mode=render_mode, variant=variant,
                         seed=seed, **scene_kw)

    # ── contact groups ──
    G_WORLD, G_ARM, G_PALM, G_LEFT, G_RIGHT = 0, 1, 2, 3, 4
    G_PART0 = 5

    def task_parts(self) -> list:
        """The parts whose contact with the robot counts for "released and clear" (default: every part)."""
        return list(self.parts)

    def _after_build(self) -> None:
        super()._after_build()
        hand = self.robot.hand_ent
        solver = self.scene.sim.rigid_solver
        grp = np.zeros(solver.n_geoms, dtype=np.int64)
        for g in self.robot.arm_ent.geoms:
            grp[g.idx] = self.G_ARM
        for link in hand.links:
            side = self.G_LEFT if "left" in link.name else self.G_RIGHT if "right" in link.name else self.G_PALM
            for g in link.geoms:
                grp[g.idx] = side
        for i, p in enumerate(self.parts):
            for g in p.entity.geoms:
                grp[g.idx] = self.G_PART0 + i
        self._n_groups = self.G_PART0 + len(self.parts)
        self._geom_group = torch.as_tensor(grp, device=self.device)
        self._pidx = {id(p): i for i, p in enumerate(self.parts)}
        self._sample_every = max(1, round(SAMPLE_DT / self.SIM_DT))
        dev = self.device
        self._steps = torch.zeros(self._B, dtype=torch.long, device=dev)
        self._F = torch.zeros(self._B, self._n_groups, self._n_groups, device=dev)
        self._last_touch = torch.zeros(self._B, device=dev)
        self._gp_prev = None
        self._speeds = torch.ones(self._B, max(1, round(STOP_WINDOW_S / self.control_dt)), device=dev)

    def group(self, part) -> int:
        return self.G_PART0 + self._pidx[id(part)]

    def _contact_matrix(self) -> torch.Tensor:
        """(B, G, G) summed contact force magnitude between contact groups, from one read of the collider."""
        cd = self.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True, keep_batch_dim=True)
        G = self._n_groups
        F = torch.zeros(self._B, G * G, device=self.device)
        ga = cd["geom_a"].to(self.device).long().reshape(self._B, -1)
        if ga.shape[1] == 0:
            return F.reshape(self._B, G, G)
        gb = cd["geom_b"].to(self.device).long().reshape(self._B, -1)
        f = cd["force"].to(self.device).reshape(self._B, -1, 3).norm(dim=-1)
        ok = (ga >= 0) & (gb >= 0)
        a = self._geom_group[ga.clamp(min=0)]
        b = self._geom_group[gb.clamp(min=0)]
        F.scatter_add_(1, a * G + b, f * ok)
        F = F.reshape(self._B, G, G)
        return F + F.transpose(1, 2)

    def contact(self, a, b) -> torch.Tensor:
        """(B,) contact force between two groups or parts at the last sample (N)."""
        a = a if isinstance(a, int) else self.group(a)
        b = b if isinstance(b, int) else self.group(b)
        return self._F[:, a, b]

    def finger_forces(self, part) -> tuple[torch.Tensor, torch.Tensor]:
        """(B,), (B,) contact force of the left and the right finger (pad and fingertip) on a part (N)."""
        return self.contact(self.G_LEFT, part), self.contact(self.G_RIGHT, part)

    def robot_on(self, parts) -> torch.Tensor:
        """(B,) contact force between any robot link and the given parts (N)."""
        idx = [self.group(p) for p in parts]
        rob = [self.G_ARM, self.G_PALM, self.G_LEFT, self.G_RIGHT]
        return self._F[:, rob][:, :, idx].sum(dim=(1, 2))

    # ── part poses ──
    def part_pose(self, part) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3) position and (B, 3, 3) rotation of a part's root body."""
        p = part.entity.get_pos().reshape(self._B, 3).to(self.device)
        q = part.entity.get_quat().reshape(self._B, 4).to(self.device)
        return p, quat_to_R(q)

    def place_free(self, part, xy, yaw: float, z: float, quat=None, envs_idx=None) -> None:
        """Put a free part's body origin at (x, y, z) with a yaw (or a full wxyz quaternion), at rest."""
        n = self._n(envs_idx)
        q = yaw_quat(yaw) if quat is None else tuple(float(v) for v in quat)
        pos = torch.tensor([[float(xy[0]), float(xy[1]), float(z)]], device=self.device).repeat(n, 1)
        qt = torch.tensor([q], device=self.device).repeat(n, 1)
        if self.n_envs <= 1:
            pos, qt = pos[0], qt[0]
        part.entity.set_pos(pos, envs_idx=envs_idx)
        part.entity.set_quat(qt, envs_idx=envs_idx)
        part.entity.zero_all_dofs_velocity(envs_idx=envs_idx)

    # ── the episode's ending: released, clear, stopped ──
    def episode_time(self) -> torch.Tensor:
        return self._steps.float() * self.SIM_DT

    def released_for(self) -> torch.Tensor:
        """(B,) seconds since the robot last touched a task part with more than CONTACT_FREE_N."""
        return self.episode_time() - self._last_touch

    def robot_stopped(self) -> torch.Tensor:
        """(B,) the grasp point's mean speed over the last STOP_WINDOW_S is below STOP_SPEED (ContactBench's
        robot_stopped, on the finger midpoint)."""
        full = self._steps >= self._speeds.shape[1] * self._n_phys_per_ctrl
        return full & (self._speeds.mean(dim=1) < STOP_SPEED)

    def _reset_tracking(self, envs_idx) -> None:
        idx = slice(None) if envs_idx is None else envs_idx
        self._steps[idx] = 0
        self._F[idx] = 0.0
        self._last_touch[idx] = 0.0
        self._speeds[idx] = 1.0
        self._gp_prev = None

    def _on_episode_start(self, envs_idx) -> None:
        if getattr(self, "_cb_built", False):
            self._reset_tracking(envs_idx)
        super()._on_episode_start(envs_idx)

    def _track(self) -> None:
        self._steps += 1
        k = int(self._steps[0])
        if k % self._n_phys_per_ctrl == 0:
            gp = self.grasp_point().to(self.device)
            if self._gp_prev is not None:
                v = (gp - self._gp_prev).norm(dim=-1) / self.control_dt
                self._speeds = torch.cat([self._speeds[:, 1:], v.reshape(-1, 1)], dim=1)
            self._gp_prev = gp
        if k % self._sample_every != 0:
            return
        self._F = self._contact_matrix()
        touching = self.robot_on(self.task_parts()) > CONTACT_FREE_N
        self._last_touch = torch.where(touching, self.episode_time(), self._last_touch)
        self._sample()

    def _sample(self) -> None:
        """Every SAMPLE_DT: update the task's own episode state (self._F holds the contacts)."""


# ── cups ─────────────────────────────────────────────────────────────────────────────────────────────────────────
CUP_H = 0.06512              # m, the kit cup's rim top above its base (mesh)
CUP_RIM_R = 0.0343           # m, outer rim radius (mesh: 68.6 mm rim)
NEST_STEP = 0.00685          # m, base-to-base step of kit cups nested in Genesis (dropped coaxially, no robot; see
                             # the module docstring: ContactBench's SDF cups settle at 4.68 mm)
CUP_COUNTS = Axis("Number of objects", {"n2": 2, "n3": 3, "n5": 5}, "n3",
                  {"n2": "2 cups", "n3": "3 cups", "n5": "5 cups"})


class _CupTask(PickPlaceTask):
    """Kit cups: their base frames, tilts and each cup's grasp record."""

    SKILLS = ("Grasping from Clutter",)
    GRIP_FORCE = 8.0             # N per finger at most (a 15 g cup)

    def n_cups(self) -> int:
        return int(self.value("Number of objects"))

    def _build_scene(self) -> None:
        self.cups = [self.add_part(cb.variant("cup"), pos=(0.3 + 0.08 * i, -0.6, 0.05), fixed=False)
                     for i in range(self.n_cups())]

    def _after_build(self) -> None:
        super()._after_build()
        dev = self.device
        n = len(self.cups)
        self._cup_z_lo = self.cups[0].z_lo      # base below the body origin (m, negative)
        self._start_base = torch.zeros(self._B, n, 3, device=dev)
        self._lift_max = torch.zeros(self._B, n, device=dev)
        self._grip_sum = torch.zeros(self._B, n, device=dev)
        self._grip_n = torch.zeros(self._B, n, device=dev)

    def cup_base(self, k: int) -> torch.Tensor:
        """(B, 3) centre of cup k's base (its axis meets the bottom face)."""
        p, R = self.part_pose(self.cups[k])
        return p + R[:, :, 2] * self._cup_z_lo

    def cup_tilt(self, k: int) -> torch.Tensor:
        """(B,) angle of cup k's axis from the vertical (rad)."""
        _, R = self.part_pose(self.cups[k])
        return torch.arccos(R[:, 2, 2].clamp(-1.0, 1.0))

    def cup_z_at(self, base_z: float) -> float:
        return base_z - self._cup_z_lo

    def _reset_tracking(self, envs_idx) -> None:
        super()._reset_tracking(envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        self._lift_max[idx] = 0.0
        self._grip_sum[idx] = 0.0
        self._grip_n[idx] = 0.0

    def _record_start(self, envs_idx) -> None:
        idx = slice(None) if envs_idx is None else envs_idx
        for k in range(len(self.cups)):
            self._start_base[idx, k] = self.cup_base(k)[idx]

    def _sample(self) -> None:
        for k, cup in enumerate(self.cups):
            rise = self.cup_base(k)[:, 2] - self._start_base[:, k, 2]
            self._lift_max[:, k] = torch.maximum(self._lift_max[:, k], rise)
            carried = rise > 0.010
            fl, fr = self.finger_forces(cup)
            self._grip_sum[:, k] += torch.where(carried, fl + fr, torch.zeros_like(fl))
            self._grip_n[:, k] += carried.float()

    def real_grasp(self, k: int, lift_min: float) -> torch.Tensor:
        """(B,) cup k was carried by finger contact (mean > 0.5 N while it was more than 10 mm up) and lifted more
        than lift_min (ContactBench's real_inside_grasp)."""
        mean = self._grip_sum[:, k] / self._grip_n[:, k].clamp(min=1.0)
        return (self._grip_n[:, k] > 0) & (mean > 0.5) & (self._lift_max[:, k] > lift_min)

    def nested_on(self, k: int, j: int, steps: int = 1) -> torch.Tensor:
        """(B,) cup k sits nested `steps` levels above cup j: axes within 2 mm, base height within 1.5 mm of
        steps x NEST_STEP, both tilts under 3 deg (ContactBench's cups_stacked / stack_remains_neat)."""
        bk, bj = self.cup_base(k), self.cup_base(j)
        off = (bk[:, :2] - bj[:, :2]).norm(dim=-1)
        dz = bk[:, 2] - bj[:, 2] - steps * NEST_STEP
        return (off < 0.002) & (dz.abs() < 0.0015) & (self.cup_tilt(k) < 3 * DEG) & (self.cup_tilt(j) < 3 * DEG)

    def _task_obs(self) -> dict[str, torch.Tensor]:
        out = {}
        for k, c in enumerate(self.cups):
            out[f"cup{k}_pos"] = c.entity.get_pos().reshape(self._B, 3)
            out[f"cup{k}_quat"] = c.entity.get_quat().reshape(self._B, 4)
        return out


@register_cb_task
class RetrieveTopCupFromStack(_CupTask):
    """Retrieve top cup from stack: lift the top cup out of a nested stack and set it upright on the table.

    Variant tokens (website variation "Number of objects", which ContactBench does not enumerate; the kit has five
    cups):

    * ``n3`` (default): three cups, ContactBench's simulated stack;
    * ``n2``: two cups, the smallest stack;
    * ``n5``: all five of the kit's cups.

    Start: the cups nested coaxially, each NEST_STEP (6.85 mm) above the one below (where Genesis's kit cups come
    to rest dropped one into another), the stack 0.1 mm over the table at (0.50, 0.10) m +- 50 mm per axis
    (ContactBench: +-50 mm) at any yaw.  The cups are set at the nest step, not dropped onto it: under the base's
    no-slip pass, cups that fell 0.1 mm into each other wedged with 20.5 N (top-middle) and 21.8 N (middle-bottom)
    and lifting the top cup lifted all three 14.9 mm; set at the step, 1.95 and 2.38 N (0.66 and 1.38 N without
    the pass, the cups weighing 0.149 N each), and the top cup came out alone.

    Checks (ContactBench's ``appendix_tasks/retrieve_top_cup_from_stack.py``): ``top_cup_on_table`` (its base
    within 1 mm of the table, upright within 3 deg, its axis more than 80 mm from the stack's),
    ``stack_remains_neat`` (the bottom cup within 3 mm of its start and upright, every other cup still nested on
    the one below: axes within 2 mm, height within 1.5 mm of the nest step, upright), ``real_grasp`` (the top cup
    was lifted more than 60 mm and the fingers held it with more than 0.5 N on average while it was more than
    10 mm up), ``released_and_clear`` (no robot contact over 0.05 N with the cups for 1 s, the grasp point 50 mm
    above the placed cup's rim) and ``robot_stopped`` (the grasp point's mean speed under 1 mm/s over 0.25 s).
    """

    TASK = "retrieve_top_cup_from_stack"
    NAME = "Retrieve top cup from stack"
    WEB_ID, PAPER_ID = "04", "4"
    SUCCESS_CRITERION = ("The robot movement stops after separating the top cup from the stack and placing it on the "
                         "table. The remaining cups should remain in a neat stack. The robot should not remain in "
                         "contact with the task objects.")
    AXES = (CUP_COUNTS,)
    STAGES = ("top cup gripped", "top cup lifted out", "top cup on the table", "released and clear")
    STACK_XY = (0.50, 0.10)      # m, the stack's nominal place (robot base frame)
    XY_BAND = 0.05               # m, uniform per axis (ContactBench: +-50 mm)
    PLACE_MIN = 0.080            # m, top cup's axis from the stack's (ContactBench's top_cup_on_table)
    LIFT_MIN = 0.060             # m (ContactBench's real_inside_grasp)

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        x = self.STACK_XY[0] + r.uniform(-self.XY_BAND, self.XY_BAND)
        y = self.STACK_XY[1] + r.uniform(-self.XY_BAND, self.XY_BAND)
        yaw = r.uniform(-math.pi, math.pi)
        for k, c in enumerate(self.cups):                     # set at the nest step (see the class docstring)
            self.place_free(c, (x, y), yaw, self.cup_z_at(TABLE_Z + 0.0001 + k * NEST_STEP), envs_idx=envs_idx)
        self._record_start(envs_idx)

    def task_parts(self) -> list:
        return list(self.cups)

    def _criteria(self) -> dict[str, torch.Tensor]:
        n = len(self.cups)
        top = n - 1
        bt, b0 = self.cup_base(top), self.cup_base(0)
        on_table = ((bt[:, 2] - TABLE_Z).abs() < 0.001) & (self.cup_tilt(top) < 3 * DEG) \
            & ((bt[:, :2] - b0[:, :2]).norm(dim=-1) > self.PLACE_MIN)
        neat = (b0[:, :2] - self._start_base[:, 0, :2]).norm(dim=-1) < 0.003
        neat &= self.cup_tilt(0) < 3 * DEG
        for k in range(1, n - 1):
            neat &= self.nested_on(k, k - 1)
        hand_up = self.grasp_point().to(self.device)[:, 2] - (bt[:, 2] + CUP_H) > 0.050
        return {
            "top_cup_on_table": on_table,
            "stack_remains_neat": neat,
            "real_grasp": self.real_grasp(top, self.LIFT_MIN),
            "released_and_clear": (self.released_for() >= STILL_S) & hand_up,
            "robot_stopped": self.robot_stopped(),
        }

    def _sample(self) -> None:
        super()._sample()
        top = len(self.cups) - 1
        fl, fr = self.finger_forces(self.cups[top])
        self.reach_stage(1, (fl > 0.5) & (fr > 0.5))
        rim_below = self._start_base[:, top - 1, 2] + CUP_H if top > 0 else self._start_base[:, 0, 2]
        self.reach_stage(2, self.cup_base(top)[:, 2] > rim_below + 0.005)
        bt = self.cup_base(top)
        self.reach_stage(3, ((bt[:, 2] - TABLE_Z).abs() < 0.001) & (self.cup_tilt(top) < 3 * DEG))
        self.reach_stage(4, self.released_for() >= STILL_S)


@register_cb_task
class StackCups(_CupTask):
    """Stack cups: nest the scattered cups into one tight, upright stack.

    Variant tokens (website variation "Number of objects", which ContactBench does not enumerate; the kit has five
    cups):

    * ``n3`` (default): three cups, ContactBench's simulated task;
    * ``n2``: two cups;
    * ``n5``: all five of the kit's cups.

    Start: the cups upright on the table at any yaw, their centres uniform in the paper's 0.15 m square about
    (0.50, 0.00) m (0.20 m for n5, see SQUARE_HALF) and at least 75 mm apart (rims 6.4 mm apart, ContactBench).

    Checks (ContactBench's ``appendix_tasks/stack_cups.py``): ``cups_stacked`` (all cups in one stack: each on
    the axis of the one below within 2 mm and NEST_STEP above it within 1.5 mm, every cup upright within 3 deg),
    ``stack_not_knocked`` (the stack's bottom cup moved less than 10 mm from its start and is upright),
    ``real_grasp`` (every other cup was lifted more than 50 mm by the fingers), ``released_and_clear`` and
    ``robot_stopped`` as in task 04.  Stages: 2, 3, ... n cups stacked, then released and clear.
    """

    TASK = "stack_cups"
    NAME = "Stack cups"
    WEB_ID, PAPER_ID = "25", "24"
    SKILLS = ("Placing under Constraints",)
    SUCCESS_CRITERION = ("The robot movement stops after all cups form a tight, upright stack (not knocked over). The "
                         "robot should not remain in contact with the task objects.")
    AXES = (CUP_COUNTS,)
    SQUARE_C = (0.50, 0.0)       # m, centre of the start square (robot base frame)
    # m, half the start square: the paper's 0.15 m square; five cups 75 mm apart fit in it only in a corner-and-
    # centre pattern (rejection sampling finds one in 0.02 % of draws), so n5 uses a 0.20 m square (1.2 %)
    SQUARE_HALF = {2: 0.075, 3: 0.075, 5: 0.100}
    MIN_SEP = 0.075              # m between cup centres (ContactBench: rims at least 6.4 mm apart)
    LIFT_MIN = 0.050             # m (ContactBench's real_inside_grasp)
    KNOCK_MAX = 0.010            # m, the bottom cup's travel (ContactBench's stack_not_knocked)

    def _build_scene(self) -> None:
        super()._build_scene()
        self.STAGES = tuple(f"{k + 1} cups stacked" for k in range(1, self.n_cups())) + ("released and clear",)

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        n = len(self.cups)
        for _ in range(10000):
            h = self.SQUARE_HALF[n]
            xy = np.array(self.SQUARE_C) + r.uniform(-h, h, (n, 2))
            d = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + np.eye(n)
            if d.min() >= self.MIN_SEP:
                break
        else:
            raise RuntimeError("no start with the cups apart")
        for k, c in enumerate(self.cups):
            self.place_free(c, xy[k], r.uniform(-math.pi, math.pi), self.cup_z_at(TABLE_Z + 0.0001),
                            envs_idx=envs_idx)
        self._record_start(envs_idx)

    def task_parts(self) -> list:
        return list(self.cups)

    def _stacks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(B,) the most cups nested in one stack (1 = none nested), and (B,) that stack's bottom cup: a cup with,
        for each level m = 1, 2, ..., a cup on its axis (within 2 mm) at m x NEST_STEP (within 1.5 mm), every
        cup upright (under 3 deg)."""
        n = len(self.cups)
        base = torch.stack([self.cup_base(k) for k in range(n)], dim=1)          # (B, n, 3)
        up = torch.stack([self.cup_tilt(k) for k in range(n)], dim=1) < 3 * DEG  # (B, n)
        off = (base[:, None, :, :2] - base[:, :, None, :2]).norm(dim=-1)         # (B, i, j)
        dz = base[:, None, :, 2] - base[:, :, None, 2]                           # z_j - z_i
        lev = torch.arange(1, n, device=self.device).float()                     # (n-1,)
        hit = (off[..., None] < 0.002) & ((dz[..., None] - lev * NEST_STEP).abs() < 0.0015) & up[:, None, :, None]
        level = hit.any(dim=2)                                                   # (B, i, n-1)
        height = 1 + torch.cumprod(level.long(), dim=2).sum(dim=2)               # (B, i)
        height = torch.where(up, height, torch.zeros_like(height))
        best, bottom = height.max(dim=1)
        return best, bottom

    def n_stacked(self) -> torch.Tensor:
        """(B,) how many cups stand nested in one stack (1 = none nested)."""
        return self._stacks()[0]

    def _criteria(self) -> dict[str, torch.Tensor]:
        n = len(self.cups)
        height, bottom = self._stacks()
        ar = torch.arange(self._B, device=self.device)
        base = torch.stack([self.cup_base(k) for k in range(n)], dim=1)
        moved = (base[ar, bottom, :2] - self._start_base[ar, bottom, :2]).norm(dim=-1)
        tilt = torch.stack([self.cup_tilt(k) for k in range(n)], dim=1)[ar, bottom]
        grasps = torch.ones(self._B, dtype=torch.bool, device=self.device)
        for k in range(n):
            grasps &= (bottom == k) | self.real_grasp(k, self.LIFT_MIN)
        top_z = base[:, :, 2].amax(dim=1)
        hand_up = self.grasp_point().to(self.device)[:, 2] - (top_z + CUP_H) > 0.050
        return {
            "cups_stacked": height == n,
            "stack_not_knocked": (moved < self.KNOCK_MAX) & (tilt < 3 * DEG),
            "real_grasp": grasps,
            "released_and_clear": (self.released_for() >= STILL_S) & hand_up,
            "robot_stopped": self.robot_stopped(),
        }

    def _sample(self) -> None:
        super()._sample()
        m = self.n_stacked()
        for k in range(2, len(self.cups) + 1):
            self.reach_stage(k - 1, m >= k)
        self.reach_stage(len(self.cups), self.released_for() >= STILL_S)


# ── a thin or small object on the platform (06) ──────────────────────────────────────────────────────────────────
PLATFORM_TOP = 0.02368       # m, the acrylic sheet's top above the platform's body origin (CAD 53.68 mm)
PLATFORM_HALF = 0.127        # m, half the 254 mm sheet
HOLD_S = 1.5                 # s, ContactBench's stably_grasped window (the hold at the top)
PLATFORM_OBJECTS = Axis("Object type", {"card": "card", "ruler": "ruler", "key1": "key_1", "nut": "nut",
                                        "allenkey": "allen_key"}, "card",
                        {"card": "Card", "ruler": "Ruler", "key1": "Key 1", "nut": "Nut", "allenkey": "Allen key"})


def box_card() -> cb.Variant:
    """The kit card with ContactBench's collider: one box, the true 85 x 55 x 1.2 mm slab (its
    ``appendix_tasks/_card_place.py``: "every card is an ANALYTIC BOX collider").  The kit's collider is a
    72-vertex hull with 3 mm corner radii; Genesis's GJK on two of those touching face to face throws the upper
    one off (two cards stacked flat 0.2 mm apart: the top card was at z = 296 mm six steps later), the box pair
    rests.  Mass, inertia, friction and the visual mesh stay the kit's.  A task softens the cards' contacts to
    CARD_TIMECONST with :func:`soften` (a card is a flexible plate, not a printed block): at the kit's 4 ms a
    six-card deck rocked 1.4 deg in its first second and its front card stood up off the deck (lean 11.2 -> 2.9
    deg) within 4 s; at 20 ms the 2-, 4- and 6-card decks stayed within 0.1 deg of their lean for 8 s."""

    def edit(root):
        for g in root.iter("geom"):
            if g.get("type") == "mesh" and g.get("contype") != "0":
                del g.attrib["mesh"]
                g.set("type", "box")
                g.set("size", f"{CARD_L / 2} {CARD_H / 2} {CARD_T / 2}")
                g.set("pos", "0 0 0")

    return derived_variant("card", "box", edit)


def soften(part, timeconst: float) -> None:
    """Give every collision geom of a part the contact time constant `timeconst` (s)."""
    for g in part.entity.geoms:
        sp = g.sol_params.cpu().numpy().copy()
        sp[0] = timeconst
        g.set_sol_params(sp)


class _HeldWindow:
    """The last HOLD_S of samples of one part in the hand: both fingers loaded, and the part's offset from the grasp
    point (ContactBench's stably_grasped: loaded in 95 % of the window, under 2 mm of slip)."""

    def __init__(self, B: int, n: int, device):
        self.loaded = torch.zeros(B, n, dtype=torch.bool, device=device)
        self.rel = torch.zeros(B, n, 3, device=device)
        self.count = torch.zeros(B, dtype=torch.long, device=device)
        self.i = 0

    def reset(self, idx) -> None:
        self.count[idx] = 0

    def push(self, loaded: torch.Tensor, rel: torch.Tensor) -> None:
        self.loaded[:, self.i] = loaded
        self.rel[:, self.i] = rel
        self.i = (self.i + 1) % self.loaded.shape[1]
        self.count += 1

    def stable(self, frac: float = 0.95, slip: float = 0.002) -> torch.Tensor:
        full = self.count >= self.loaded.shape[1]
        oldest = self.rel[:, self.i]
        moved = (self.rel - oldest[:, None]).norm(dim=-1).amax(dim=1)
        return full & (self.loaded.float().mean(dim=1) >= frac) & (moved < slip)


@register_cb_task
class PickUpObjectFromPlatform(PickPlaceTask):
    """Pick up object from platform: lift a thin or small object off the raised platform and hold it stably.

    Variant tokens (website variation "Object type", all five):

    * ``card`` (default): the kit card, 85 x 55 x 1.2 mm, 6.9 g (the paper's "Pick up card from platform");
    * ``ruler``: the kit ruler, 137 x 25 x 2 mm, 7.3 g;
    * ``key1``: kit key 1, 49.7 x 20 x 2.5 mm, 1.4 g (a 20 mm bow and a 9 mm blade);
    * ``nut``: the kit nut, 15.5 mm across flats, 7 mm thick, 1 g;
    * ``allenkey``: the kit Allen key, an L of 5 mm bar, legs 67.5 and 30 mm, 1.9 g.

    Start: the kit platform (its 254 mm acrylic sheet 53.7 mm above the table) at (0.50, 0.06) m +- 20 mm, yaw
    +- 8 deg; the object flat on the sheet, its centre +- 30 mm (along the platform's x) and +- 20 mm (y) from the
    sheet's centre (ContactBench's sim starts it 40 mm in from the edge only because its robot cannot reach further;
    here the centre is in reach), at least 50 mm in from every edge.  The elongated objects lie along the
    platform's y axis +- 5 deg, key 1's blade and the Allen key's long leg toward +y (ContactBench's sim: one fixed
    orientation); the nut at any yaw.  The paper's photo has the card dead centre.  The platform's printed frame
    rises 6.3 mm above the sheet along its whole -y edge and 1.3-6.3 mm at its corners; the middle 194 mm of the
    +y edge is open, and that is the edge an object can be slid over.

    Checks (ContactBench's ``appendix_tasks/pick_up_object_on_platform.py``): ``starts_mid_platform`` (the object
    started more than 50 mm in from the sheet's edges), ``lifted_off_platform`` (its centre 30 mm above where it
    started and not touching the platform) and ``stably_grasped`` (over the last 1.5 s both fingers on it with more
    than 0.5 N in 95 % of the samples, and it moved less than 2 mm relative to the grasp point).
    """

    TASK = "pick_up_object_from_platform"
    NAME = "Pick up object from platform"
    WEB_ID, PAPER_ID = "06", "6"
    SKILLS = ("Grasping Thin or Small Objects",)
    SUCCESS_CRITERION = "The target object is stably grasped by the robot and lifted off the platform."
    AXES = (PLATFORM_OBJECTS,)
    STAGES = ("object pinched", "object lifted off the platform", "object held stably")
    PLATFORM_XY = (0.50, 0.06)   # m
    PLATFORM_BAND = 0.020        # m, uniform per axis
    PLATFORM_YAW = 8 * DEG
    OBJ_BAND = (0.030, 0.020)    # m, the object's centre about the sheet's centre (platform frame)
    OBJ_YAW = 5 * DEG            # elongated objects: about the platform's y axis
    MID_MIN = 0.050              # m, ContactBench's starts_mid_platform
    LIFT_MIN = 0.030             # m, ContactBench's lifted_off_platform

    def _build_scene(self) -> None:
        self.platform = self.add_part(cb.variant("platform"), pos=(0.5, 0.06, 0.03), fixed=True)
        asset = self.value("Object type")
        v = box_card() if asset == "card" else cb.variant(asset)
        self.obj = self.add_part(v, pos=(0.3, -0.6, 0.02), fixed=False)

    def task_parts(self) -> list:
        return [self.obj]

    def _after_build(self) -> None:
        super()._after_build()
        if self.chosen["Object type"] == "card":
            soften(self.obj, CARD_TIMECONST)
        dev = self.device
        self._held = _HeldWindow(self._B, round(HOLD_S / SAMPLE_DT), dev)
        self._start = torch.zeros(self._B, 3, device=dev)
        self._mid = torch.zeros(self._B, dtype=torch.bool, device=dev)

    def sheet_frame(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3) centre of the sheet's top face and (B, 3, 3) the platform's rotation."""
        p, R = self.part_pose(self.platform)
        return p + R[:, :, 2] * PLATFORM_TOP, R

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        tok = self.chosen["Object type"]
        px = self.PLATFORM_XY[0] + r.uniform(-self.PLATFORM_BAND, self.PLATFORM_BAND)
        py = self.PLATFORM_XY[1] + r.uniform(-self.PLATFORM_BAND, self.PLATFORM_BAND)
        pyaw = r.uniform(-self.PLATFORM_YAW, self.PLATFORM_YAW)
        self.place(self.platform, (px, py), pyaw, envs_idx=envs_idx)
        u, v = r.uniform(-self.OBJ_BAND[0], self.OBJ_BAND[0]), r.uniform(-self.OBJ_BAND[1], self.OBJ_BAND[1])
        c, s = math.cos(pyaw), math.sin(pyaw)
        x, y = px + c * u - s * v, py + s * u + c * v
        if tok == "nut":
            yaw = r.uniform(-math.pi, math.pi)
        else:   # the body's +x axis toward the platform's +y (the Allen key's long leg ends at its -x)
            yaw = pyaw + (-1.0 if tok == "allenkey" else 1.0) * math.pi / 2 + r.uniform(-self.OBJ_YAW, self.OBJ_YAW)
        top = TABLE_Z - self.platform.z_lo + PLATFORM_TOP
        self.place_free(self.obj, (x, y), yaw, top - self.obj.z_lo + 0.0001, envs_idx=envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        p, _ = self.part_pose(self.obj)
        self._start[idx] = p[idx]
        centre, R = self.sheet_frame()
        local = torch.einsum("bji,bj->bi", R, p - centre)
        self._mid[idx] = (PLATFORM_HALF - local[:, :2].abs().amax(dim=1) > self.MID_MIN)[idx]

    def _reset_tracking(self, envs_idx) -> None:
        super()._reset_tracking(envs_idx)
        if hasattr(self, "_held"):
            self._held.reset(slice(None) if envs_idx is None else envs_idx)

    def lifted(self) -> torch.Tensor:
        p, _ = self.part_pose(self.obj)
        return (p[:, 2] - self._start[:, 2] >= self.LIFT_MIN) & (self.contact(self.obj, self.platform)
                                                                   < CONTACT_FREE_N)

    def _sample(self) -> None:
        fl, fr = self.finger_forces(self.obj)
        loaded = (fl > 0.5) & (fr > 0.5)
        p, _ = self.part_pose(self.obj)
        self._held.push(loaded, p - self.grasp_point().to(self.device))
        up = self.lifted()
        self.reach_stage(1, loaded)
        self.reach_stage(2, loaded & up)
        self.reach_stage(3, up & self._held.stable())

    def _criteria(self) -> dict[str, torch.Tensor]:
        return {
            "starts_mid_platform": self._mid.clone(),
            "lifted_off_platform": self.lifted(),
            "stably_grasped": self._held.stable(),
        }

    def _task_obs(self) -> dict[str, torch.Tensor]:
        return {"object_pos": self.obj.entity.get_pos().reshape(self._B, 3),
                "object_quat": self.obj.entity.get_quat().reshape(self._B, 4),
                "platform_pos": self.platform.entity.get_pos().reshape(self._B, 3),
                "platform_quat": self.platform.entity.get_quat().reshape(self._B, 4)}


# ── a card from the deck in the card holder (05) ─────────────────────────────────────────────────────────────────
CARD_L = 0.085               # m, card length (85 x 55 x 1.2 mm)
CARD_T = 0.0012              # m, card thickness
CARD_H = 0.055               # m, card height standing in the slot
HOLDER_FLOOR = -0.0166       # m, the slot floor's top in the holder's body frame (its hull)
HOLDER_SLOT = 0.0071         # m, the slot's half width at its walls (14.2 mm)
HOLDER_POST = 0.0183         # m, the top of the posts at the slot's ends (the deck leans on their corner)
HOLDER_LEN = 0.0433          # m, the end walls' inner faces (the slot is 86.6 mm long)
DECK_GAP = 0.00002           # m between the cards' faces at the start
DECK_LIFT = 0.0002           # m, the cards' feet over the floor at the start
DECK_FOOT = 0.0001           # m, the front card's foot off the +y wall at the start (the deck at rest)
CARD_TIMECONST = 0.020       # s, contact time constant of the cards (decks stand at 20 ms, not at 4 ms: box_card)
CARD_COUNTS = Axis("Number of objects", {"n2": 2, "n4": 4, "n6": 6}, "n4",
                   {"n2": "2 cards", "n4": "4 cards", "n6": "6 cards"})


def deck_pose(n: int) -> tuple[float, float, float, float]:
    """The deck's rest pose in the holder's frame: the lean (rad, tops toward -y), the rear card's centre (y, z)
    and the horizontal pitch between cards.  All cards parallel, DECK_GAP apart, their feet DECK_LIFT over the
    floor, the rear card's back face on the -y posts' top corner, the front card's foot DECK_FOOT from the +y wall:
    the steepest such lean (ContactBench's closed-form deck).  With the foot 0.4 mm off the wall the deck settled
    1.5 deg steeper in the first second; at 0.1 mm it starts at rest."""
    best = None
    for th in np.radians(np.arange(3.0, 25.0, 0.05)):
        c, sn = math.cos(th), math.sin(th)
        s = (HOLDER_FLOOR + DECK_LIFT - HOLDER_POST) / c + CARD_H / 2
        yr = -HOLDER_SLOT + CARD_T / 2 * c - s * sn
        zr = HOLDER_POST + CARD_T / 2 * sn + s * c
        pitch = (CARD_T + DECK_GAP) / c
        foot = yr + (n - 1) * pitch + CARD_H / 2 * sn + CARD_T / 2 * c
        if foot <= HOLDER_SLOT - DECK_FOOT:
            best = (float(th), float(yr), float(zr), float(pitch))
    return best


@register_cb_task
class RetrieveSingleCardFromDeck(PickPlaceTask):
    """Retrieve single card from deck: take one card out of the deck in the card holder and lay it on the table.

    Variant tokens (website variation "Number of objects", which ContactBench does not enumerate; the holder's
    14.2 mm slot takes up to about ten 1.2 mm cards):

    * ``n4`` (default): four cards, ContactBench's simulated deck (the deck leans 14.8 deg);
    * ``n2``: two cards, the smallest deck (18.5 deg);
    * ``n6``: six cards (10.9 deg), the fullest deck that stands in Genesis.  Eight would lean 7.1 deg, where a
      0.2 mm rise of the front card's centre of mass is all that holds its lean, and it stood up off the deck (7.1
      -> 1.5 deg) within 10 s.

    Start: the kit card holder at (0.50, 0.00) m +- 20 mm, its slot along the world's y axis +- 8 deg; the cards
    stand in its slot as ContactBench lays its deck out in closed form: parallel, DECK_GAP (0.02 mm) apart, their
    feet on the floor, the rear card leaning on the posts' top corner, as steep as the slot allows
    (``deck_pose``).  The front card faces the robot.  The cards are the kit's with ContactBench's box collider and
    the softened contact of :func:`box_card`.

    Checks (ContactBench's ``appendix_tasks/retrieve_card_from_deck.py``): ``single_card_on_table`` (one card lies
    on a face, |n_z| > 0.95, its centre under 4 mm above the table, outside the holder), ``deck_remains_neat``
    (every other card moved under 5 mm and turned under 3 deg from its start, and is still in the slot),
    ``released_and_clear`` (no robot contact with the cards or the holder for 1 s, the grasp point 50 mm above the
    card on the table) and ``robot_stopped`` (the criterion's "the robot movement stops").
    """

    TASK = "retrieve_single_card_from_deck"
    NAME = "Retrieve single card from deck"
    WEB_ID, PAPER_ID = "05", "5"
    SKILLS = ("Grasping from Clutter", "Grasping Thin or Small Objects")
    SUCCESS_CRITERION = ("The robot movement stops after separating a single card from the deck and placing it on "
                         "the table. The remaining cards should remain a neat deck in the cardholder. The robot "
                         "should not remain in contact with the task objects.")
    AXES = (CARD_COUNTS,)
    STAGES = ("a card pinched", "a card out of the holder", "a card on the table", "released and clear")
    HOLDER_XY = (0.50, 0.00)     # m
    HOLDER_BAND = 0.020          # m
    HOLDER_YAW = 8 * DEG         # about the slot along the world's y axis
    MAX_COLLISION_PAIRS = 600
    # the cards' boxes against each other: GJK on two touching boxes let a leaning n4 deck rock 11 deg in its
    # first 0.4 s and settle 4 deg off its start; Genesis's box-box routine keeps it within 1.5 deg
    BOX_BOX_DETECTION = True

    def _build_scene(self) -> None:
        self.holder = self.add_part(cb.variant("card_holder"), pos=(0.5, 0.0, 0.02), yaw=math.pi / 2, fixed=True)
        n = int(self.value("Number of objects"))
        self.cards = [self.add_part(box_card(), pos=(0.3 + 0.1 * i, -0.6, 0.01), fixed=False) for i in range(n)]

    def task_parts(self) -> list:
        return [*self.cards, self.holder]

    def _after_build(self) -> None:
        super()._after_build()
        for c in self.cards:
            soften(c, CARD_TIMECONST)
        n = len(self.cards)
        self._start_p = torch.zeros(self._B, n, 3, device=self.device)
        self._start_n = torch.zeros(self._B, n, 3, device=self.device)

    def holder_frame(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.part_pose(self.holder)

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        hx = self.HOLDER_XY[0] + r.uniform(-self.HOLDER_BAND, self.HOLDER_BAND)
        hy = self.HOLDER_XY[1] + r.uniform(-self.HOLDER_BAND, self.HOLDER_BAND)
        hyaw = math.pi / 2 + r.uniform(-self.HOLDER_YAW, self.HOLDER_YAW)
        self.place(self.holder, (hx, hy), hyaw, envs_idx=envs_idx)
        hz = TABLE_Z - self.holder.z_lo
        th, yr, zr, pitch = deck_pose(len(self.cards))
        c, sn = math.cos(th), math.sin(th)
        Rh = np.array([[math.cos(hyaw), -math.sin(hyaw), 0.0], [math.sin(hyaw), math.cos(hyaw), 0.0], [0, 0, 1.0]])
        # card frame in the holder: x along the slot, y up the lean, z into the deck (thickness)
        Rc = Rh @ np.array([[1.0, 0.0, 0.0], [0.0, -sn, -c], [0.0, c, -sn]])
        quat = R_to_quat(Rc)
        for i, card in enumerate(self.cards):
            local = np.array([0.0, yr + i * pitch, zr])
            w = np.array([hx, hy, hz]) + Rh @ local
            self.place_free(card, w[:2], 0.0, w[2], quat=quat, envs_idx=envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        for i, card in enumerate(self.cards):
            p, R = self.part_pose(card)
            self._start_p[idx, i] = p[idx]
            self._start_n[idx, i] = R[idx, :, 2]

    def card_local(self, i: int) -> torch.Tensor:
        """(B, 3) card i's centre in the holder's frame."""
        ph, Rh = self.holder_frame()
        p, _ = self.part_pose(self.cards[i])
        return torch.einsum("bji,bj->bi", Rh, p - ph)

    def in_slot(self, i: int) -> torch.Tensor:
        loc = self.card_local(i)
        return (loc[:, 0].abs() < HOLDER_LEN) & (loc[:, 1].abs() < HOLDER_SLOT + 0.010) & (loc[:, 2] < 0.04)

    def flat_on_table(self, i: int) -> torch.Tensor:
        p, R = self.part_pose(self.cards[i])
        loc = self.card_local(i)
        out = (loc[:, 0].abs() > 0.0453 + 0.02) | (loc[:, 1].abs() > 0.025 + 0.0275)
        return (R[:, 2, 2].abs() > 0.95) & (p[:, 2] - TABLE_Z < 0.004) & out

    def _neat(self, i: int) -> torch.Tensor:
        p, R = self.part_pose(self.cards[i])
        moved = (p - self._start_p[:, i]).norm(dim=-1)
        turn = torch.arccos((R[:, :, 2] * self._start_n[:, i]).sum(-1).abs().clamp(max=1.0))
        return (moved < 0.005) & (turn < 3 * DEG) & self.in_slot(i)

    def _outcome(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B,) one card flat on the table, (B,) every other card neat, (B,) that card's index."""
        n = len(self.cards)
        flat = torch.stack([self.flat_on_table(i) for i in range(n)], dim=1)
        neat = torch.stack([self._neat(i) for i in range(n)], dim=1)
        one = flat.sum(dim=1) == 1
        k = flat.float().argmax(dim=1)
        others = (neat | torch.nn.functional.one_hot(k, n).bool()).all(dim=1)
        return one, others, k

    def _criteria(self) -> dict[str, torch.Tensor]:
        one, others, k = self._outcome()
        pk = torch.stack([self.part_pose(c)[0] for c in self.cards], dim=1)[torch.arange(self._B), k]
        hand_up = self.grasp_point().to(self.device)[:, 2] - pk[:, 2] > 0.050
        return {
            "single_card_on_table": one,
            "deck_remains_neat": others,
            "released_and_clear": (self.released_for() >= STILL_S) & hand_up,
            "robot_stopped": self.robot_stopped(),
        }

    def _sample(self) -> None:
        pinched = torch.zeros(self._B, dtype=torch.bool, device=self.device)
        out = torch.zeros_like(pinched)
        for i, card in enumerate(self.cards):
            fl, fr = self.finger_forces(card)
            pinched |= (fl > 0.5) & (fr > 0.5)
            out |= ~self.in_slot(i)
        self.reach_stage(1, pinched)
        self.reach_stage(2, out)
        one, _, _ = self._outcome()
        self.reach_stage(3, one)
        self.reach_stage(4, one & (self.released_for() >= STILL_S))

    def _task_obs(self) -> dict[str, torch.Tensor]:
        out = {"holder_pos": self.holder.entity.get_pos().reshape(self._B, 3),
               "holder_quat": self.holder.entity.get_quat().reshape(self._B, 4)}
        for i, c in enumerate(self.cards):
            out[f"card{i}_pos"] = c.entity.get_pos().reshape(self._B, 3)
            out[f"card{i}_quat"] = c.entity.get_quat().reshape(self._B, 4)
        return out


# ── hang an object on the hanging board (09) ─────────────────────────────────────────────────────────────────────
# The hooks in the board's body frame, measured off the kit's visual mesh (ContactBench's CAD numbers, shifted by
# the kit's origin: x + 120.5 mm, y + 25 mm, z - 90.5 mm).  A hook points along +x from the wall's front face.
HOOK_YS = (-0.056, 0.0, 0.056)      # m, the three hooks' centre-lines along the board's y
HOOK_BAR_Z = 0.0645                 # m, the bar's centre-line (the bar is z 61.5..67.5 mm)
HOOK_HALF = 0.003                   # m, half the 6 x 6 mm bar
HOOK_FILLET = 0.002                 # m, the bar's corner fillets
HOOK_WALL_X = -0.0095               # m, the wall's front face
HOOK_BAR_X0 = 0.0                   # m, where the gusset ends and the bar's flat top begins
HOOK_BEND_C = (0.02146, 0.0715)     # m, (x, z) centre of the 60 deg bend: arcs of 4 mm (top) and 10 mm (underside)
HOOK_R_CL = 0.007                   # m, the bend's centre-line radius
HOOK_STUB_ANG = math.radians(60.0)  # the stub rises at 60 deg ...
HOOK_STUB_LEN = 0.00796             # m, ... from the bend's end to the cap's centre
HOOK_CAP_R = 0.003                  # m, the rounded tip
HOOK_CAP_C = (HOOK_BEND_C[0] + HOOK_R_CL * math.sin(HOOK_STUB_ANG) + HOOK_STUB_LEN * math.cos(HOOK_STUB_ANG),
              HOOK_BEND_C[1] - HOOK_R_CL * math.cos(HOOK_STUB_ANG) + HOOK_STUB_LEN * math.sin(HOOK_STUB_ANG))
HOOK_TIP_X = HOOK_CAP_C[0] + HOOK_CAP_R                  # m, the hook's outermost point (34.5 mm)
# the gusset between the wall and the bar's top (x, z of its top edge, the visual mesh's profile)
HOOK_GUSSET = ((-0.0105, 0.0830), (-0.0040, 0.07183), (-0.0020, 0.06885), (0.0, 0.06773))
# the kit's hulls of the hooks (each fills the bend and the stub: 14 x 8 mm where the hook's section is 6 x 6 mm)
# and of the gussets; hull c00 also holds a piece of the wall, which goes back in as a box
HOOK_KIT_HULLS = ("00", "04", "09", "10", "11", "12", "13", "28", "30")
HOOK_WALL_PATCH = ((-0.0205, -0.0637, 0.0570), (-0.0085, -0.0484, 0.0824))     # m, that piece of the wall (lo, hi)


def hook_xz(u: float) -> tuple[float, float]:
    """The hook's centre-line in its own x-z section at arc length ``u`` from the cap's centre inward (toward the
    wall): u < 0 beyond the tip along the stub, 0..stub the straight stub, then the bend, then the flat bar
    (ContactBench's ``HookPath``)."""
    a = HOOK_STUB_ANG
    if u <= HOOK_STUB_LEN:
        return HOOK_CAP_C[0] - u * math.cos(a), HOOK_CAP_C[1] - u * math.sin(a)
    if u <= HOOK_STUB_LEN + HOOK_R_CL * a:
        phi = a - (u - HOOK_STUB_LEN) / HOOK_R_CL
        return HOOK_BEND_C[0] + HOOK_R_CL * math.sin(phi), HOOK_BEND_C[1] - HOOK_R_CL * math.cos(phi)
    return HOOK_BEND_C[0] - (u - HOOK_STUB_LEN - HOOK_R_CL * a), HOOK_BAR_Z


def hook_u_of_bar_x(x: float) -> float:
    """Arc length of the point on the flat bar at x."""
    return HOOK_STUB_LEN + HOOK_R_CL * HOOK_STUB_ANG + (HOOK_BEND_C[0] - x)


def hook_polyline(n: int = 160) -> np.ndarray:
    """(n, 2) x-z points of the centre-line from the cap's tip to the gusset (ContactBench samples 160)."""
    us = np.linspace(-HOOK_CAP_R, hook_u_of_bar_x(HOOK_BAR_X0), n)
    return np.array([hook_xz(float(u)) for u in us])


def _bar_outline(z_lo: float | None = None, z_hi: float | None = None, n_arc: int = 5) -> np.ndarray:
    """(k, 2) outline of the bar's section, (across = board y, normal), its corners rounded; with z_lo/z_hi the
    outline of the root (bottom and top heights given, same width)."""
    c = HOOK_HALF - HOOK_FILLET
    lo = -HOOK_HALF if z_lo is None else z_lo
    hi = HOOK_HALF if z_hi is None else z_hi
    pts = []
    for cu, cv, a0 in ((c, hi - HOOK_FILLET, 0.0), (-c, hi - HOOK_FILLET, 90.0), (-c, lo + HOOK_FILLET, 180.0),
                       (c, lo + HOOK_FILLET, 270.0)):
        for a in np.radians(a0 + np.linspace(0.0, 90.0, n_arc)):
            pts.append((cu + HOOK_FILLET * math.cos(a), cv + HOOK_FILLET * math.sin(a)))
    return np.array(pts)


def _hook_hulls(y: float) -> list[np.ndarray]:
    """Convex pieces of one hook (board frame): the gusset root in three slices, the straight bar, the 60 deg
    bend in four 15 deg slices, and the stub with its rounded cap.  Each piece is the hull of the bar's section
    at its ends (the cap: the section turned about the cap's centre), so no piece is fatter than the hook."""
    def station(x, z, elev):           # the bar's section at a centre-line point, the centre-line rising at elev
        sec = _bar_outline()
        m = np.array([-math.sin(elev), math.cos(elev)])
        return np.column_stack([x + sec[:, 1] * m[0], y + sec[:, 0], z + sec[:, 1] * m[1]])

    def root(x, z_top):
        sec = _bar_outline(-HOOK_HALF, z_top - HOOK_BAR_Z)
        return np.column_stack([np.full(len(sec), x), y + sec[:, 0], HOOK_BAR_Z + sec[:, 1]])

    hulls = [np.vstack([root(x0, z0), root(x1, z1)]) for (x0, z0), (x1, z1) in zip(HOOK_GUSSET[:-1], HOOK_GUSSET[1:])]
    hulls.append(np.vstack([station(HOOK_BAR_X0, HOOK_BAR_Z, 0.0), station(HOOK_BEND_C[0], HOOK_BAR_Z, 0.0)]))
    phis = np.linspace(0.0, HOOK_STUB_ANG, 5)
    for p0, p1 in zip(phis[:-1], phis[1:]):
        hulls.append(np.vstack([station(HOOK_BEND_C[0] + HOOK_R_CL * math.sin(p), HOOK_BEND_C[1] - HOOK_R_CL * math.cos(p),
                                        p) for p in (p0, p1)]))
    x0, z0 = hook_xz(HOOK_STUB_LEN)
    cap = [station(x0, z0, HOOK_STUB_ANG)]
    for t in np.radians(np.arange(0.0, 180.0, 15.0)):
        cap.append(station(HOOK_CAP_C[0], HOOK_CAP_C[1], HOOK_STUB_ANG + t))
    hulls.append(np.vstack(cap))
    return hulls


def hook_board() -> cb.Variant:
    """The kit's hanging board with its hooks' collision rebuilt from the hook's real section.

    The kit's convex decomposition gives each hook one hull for the stub and the bend and one for the bar, each
    up to 14 x 8 mm across where the hook is a 6 x 6 mm bar with 2 mm fillets: no hole of the kit's wrench
    (4.5 mm free radius in its hulls) or ruler (4.2 mm) can pass over it.  Those hulls (and the gussets') are
    replaced by convex pieces of the real section swept along the measured centre-line: the root in three
    slices under the gusset's profile, the bar, the bend in four 15 deg slices (each within 0.09 mm of the
    true arcs) and the stub with its 3 mm cap.  A hole of radius r on the bar then has r - 3.41 mm of play at
    the fillets, as on the printed board.  The visual mesh, the board's mass and the wall's hulls are the kit's;
    the piece of wall inside hull c00 goes back in as a box.  The pieces are written as OBJ files next to the
    derived MJCF (``derived_variant``)."""
    out = _CACHE / "hanging_board_hooks"

    def edit(root):
        out.mkdir(parents=True, exist_ok=True)
        asset, body = root.find("asset"), root.find("worldbody").find("body")
        drop = {f"hanging_board_c{k}" for k in HOOK_KIT_HULLS}
        tmpl = None
        for g in list(body.findall("geom")):
            if g.get("name") in drop:
                tmpl = dict(g.attrib)
                body.remove(g)
                mesh = asset.find(f"mesh[@name='{g.get('mesh')}']")
                if mesh is not None:
                    asset.remove(mesh)
        keep = {k: tmpl[k] for k in ("group", "friction", "solimp", "rgba") if k in tmpl}
        k = 0
        for y in HOOK_YS:
            for pts in _hook_hulls(y):
                f = out / f"hook_{k:02d}.obj"
                _write_hull(pts, f)
                ET.SubElement(asset, "mesh", {"name": f"c_hook_{k:02d}", "file": str(f)})
                ET.SubElement(body, "geom", {"name": f"hook_c{k:02d}", "type": "mesh", "mesh": f"c_hook_{k:02d}",
                                             **keep})
                k += 1
        lo, hi = (np.array(v) for v in HOOK_WALL_PATCH)
        ET.SubElement(body, "geom", {"name": "wall_patch", "type": "box", **keep,
                                     "size": " ".join(f"{v:.5f}" for v in (hi - lo) / 2),
                                     "pos": " ".join(f"{v:.5f}" for v in (hi + lo) / 2)})

    return derived_variant("hanging_board", "hooks", edit)


HANG_OBJECTS = Axis("Object type", {"keychain": "keychain", "wrench": "wrench", "ruler": "ruler"}, "wrench",
                    {"keychain": "Keychain", "wrench": "Wrench", "ruler": "Ruler"})
# the plates in their body frames, measured off the kit's meshes: the hole's centre, the CAD's 10 mm hole and the
# radius the kit's collision hulls leave free in it, the centre of mass along x, the thickness, and the half
# width across the handle (at x = 0, and its slope along x) where the pads pinch
HANG_PLATES = {
    "wrench": dict(hole=(-0.04904, 0.0, 0.0), r_hole=0.0050, r_free=0.00493, com_x=0.00417, thick=0.0075,
                   half_w=(0.00609, -0.0252)),
    "ruler": dict(hole=(0.05899, 0.0, 0.0), r_hole=0.0050, r_free=0.00493, com_x=-0.00261, thick=0.0020,
                  half_w=(0.0125, 0.0)),
}

PLATE_SECTORS = 24           # convex pieces round a plate's hole (15 deg each)
PLATE_CUT = 0.008            # m, the rebuilt end of a plate: within 8 mm of its hole's centre along its length


def _clip_points(V: np.ndarray, F: np.ndarray, planes) -> np.ndarray:
    """The corners of the surface (V, F) clipped to the half-spaces n . (x - o) >= 0 (each triangle clipped in
    turn): the points whose convex hull is the hull of the solid's part in that region."""
    tri = V[F]
    keep = np.ones(len(F), bool)
    for n, o in planes:
        keep &= ((tri - o) @ n >= 0.0).any(axis=1)
    out = []
    for t in tri[keep]:
        poly = list(t)
        for n, o in planes:
            nxt = []
            for i, a in enumerate(poly):
                b = poly[(i + 1) % len(poly)]
                da, db = float((a - o) @ n), float((b - o) @ n)
                if da >= 0.0:
                    nxt.append(a)
                if (da >= 0.0) != (db >= 0.0):
                    nxt.append(a + (b - a) * (da / (da - db)))
            poly = nxt
            if not poly:
                break
        out.extend(poly)
    return np.array(out, dtype=float).reshape(-1, 3)


def _plate_pieces(V: np.ndarray, F: np.ndarray, hulls: list, P: dict) -> tuple[list, list]:
    """A plate's hole end rebuilt from its visual mesh (V, F; body frame): the plate within PLATE_CUT of the hole's
    centre along its length, in PLATE_SECTORS wedges about the hole's axis, each piece the corners of the visual
    solid in its wedge (their hull is the piece).  ``hulls`` are the kit's hulls as (V, F); each comes back as None
    (clear of the end: kept as it is), False (inside it: dropped) or the corners of its part outside the end."""
    hx, hy = P["hole"][0], P["hole"][1]
    side = -1.0 if hx < P["com_x"] else 1.0
    cut = (np.array([side, 0.0, 0.0]), np.array([hx - side * PLATE_CUT, 0.0, 0.0]))   # into the end
    kept = []
    for hv, hf in hulls:
        s = (hv[:, 0] - cut[1][0]) * side
        kept.append(None if s.max() <= 0.0 else False if s.min() >= 0.0 else
                    _clip_points(hv, hf, [(-cut[0], cut[1])]))
    o = np.array([hx, hy, 0.0])
    pieces = []
    for i in range(PLATE_SECTORS):
        a0, a1 = 2.0 * math.pi * i / PLATE_SECTORS, 2.0 * math.pi * (i + 1) / PLATE_SECTORS
        pts = _clip_points(V, F, [cut, (np.array([-math.sin(a0), math.cos(a0), 0.0]), o),
                                  (np.array([math.sin(a1), -math.cos(a1), 0.0]), o)])
        if len(pts) >= 4:
            pieces.append(pts)
    return pieces, kept

def _write_hull(pts: np.ndarray, path: Path) -> None:
    """Write the convex hull of `pts` as an OBJ file (outward faces; atomically)."""
    from scipy.spatial import ConvexHull

    h = ConvexHull(pts)
    used = np.unique(h.simplices)
    idx = np.full(len(pts), -1)
    idx[used] = np.arange(len(used))
    lines = [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in pts[used]]
    for f, eq in zip(h.simplices, h.equations):
        a, b, c = pts[f]
        if np.cross(b - a, c - a) @ eq[:3] < 0.0:
            f = f[[0, 2, 1]]
        lines.append("f " + " ".join(str(idx[i] + 1) for i in f))
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)

def plate_with_hole(tok: str) -> cb.Variant:
    """The kit's wrench or ruler with the end round its hole rebuilt from its visual mesh.

    The kit's convex decomposition closes the 10 mm hole to 4.5 mm (wrench) and 4.2 mm (ruler) of free radius:
    a 7.5 mm thick sleeve that tight on the hook's 7 mm bend has its axis within a 0.2 mm window (the true hole:
    1.2 mm).  The end within PLATE_CUT of the hole's centre is rebuilt in PLATE_SECTORS 15 deg wedges about the
    hole's axis, each the convex hull of the visual solid in its wedge (``_plate_pieces``); the kit's hulls are
    clipped to the rest of the plate.  The hole keeps 4.94 mm (wrench) / 4.92 mm (ruler) free at its mid-plane
    (each wedge bridges its 15 deg of the hole's 37- / 34-gon); the pieces stand at most 0.25 mm (wrench: the
    0.2 mm dish of its faces round the hole) / 0.13 mm (ruler) outside the visual mesh.  The visual mesh and the
    inertia are the kit's."""
    import trimesh

    out = _CACHE / f"{tok}_hole"
    P = HANG_PLATES[tok]

    def edit(root):
        out.mkdir(parents=True, exist_ok=True)
        meshdir = Path(root.find("compiler").get("meshdir"))
        asset, body = root.find("asset"), root.find("worldbody").find("body")

        def load(g):
            m = asset.find(f"mesh[@name='{g.get('mesh')}']")
            t = trimesh.load(meshdir / m.get("file"), force="mesh")
            pos = np.array([float(v) for v in g.get("pos", "0 0 0").split()])
            return m, np.asarray(t.vertices) + pos, np.asarray(t.faces)

        _, V, F = load(body.find(f"geom[@name='{tok}_visual']"))
        cols = [g for g in body.findall("geom") if g.get("group") == "3"]
        loaded = [load(g) for g in cols]
        pieces, kept = _plate_pieces(V, F, [(v, f) for _, v, f in loaded], P)
        keep = {k: cols[0].get(k) for k in ("group", "friction", "solimp", "rgba") if cols[0].get(k) is not None}
        for g, (m, _, _), k in zip(cols, loaded, kept):
            if k is None:
                continue
            body.remove(g)
            asset.remove(m)
            if k is not False:
                pieces.append(k)
        for i, pts in enumerate(pieces):
            f = out / f"piece_{i:02d}.obj"
            _write_hull(pts, f)
            ET.SubElement(asset, "mesh", {"name": f"c_{tok}_p{i:02d}", "file": str(f)})
            ET.SubElement(body, "geom", {"name": f"{tok}_p{i:02d}", "type": "mesh", "mesh": f"c_{tok}_p{i:02d}", **keep})

    return derived_variant(tok, "hole", edit)



class _ClosedRing:
    """Mixin (listed before the task's base class) for the scenes with the kit's keyring as its CAD draws it
    (``_KeychainTask``): the keychain stays whole.  On that ring, one rigid body whose split ends lie 0.4 mm apart
    against key plates 2.5-6 mm thick, no part can come on or off, so a part's linking number with it
    (``linking_number``) cannot change; the simulation can still pass a part through the band where it lands hard on
    it (``_base`` module docstring, "Physics").  After every physics step each part's linking number is compared with
    its value at the episode's start (a sign flip counts too); a change ends the episode as a failure, as a blow-up
    does (``keychain_intact`` False, ``info["keychain_broken"]``)."""

    _ring_ref: torch.Tensor | None = None       # (B, n) the parts' linking numbers at the episode's start
    _ring_broken: torch.Tensor | None = None    # (B,) a linking number has changed since

    def _ring_links(self) -> torch.Tensor | None:
        """(B, n) each part's linking number with the keyring; None in a scene without it."""
        raise NotImplementedError

    def keychain_intact(self) -> torch.Tensor:
        """(B,) no part's linking number with the keyring has changed since the episode started."""
        if self._ring_broken is None:
            return torch.ones(self._B, dtype=torch.bool, device=self.device)
        return ~self._ring_broken.to(self.device)

    def keychain_rebase(self, envs_idx=None) -> None:
        """Take the parts' linking numbers now as the episode's reference, the keychain whole: at the episode's start,
        and after a state set directly mid-episode (a test's, a saved state loaded), which is no pass through the
        band."""
        links = self._ring_links()
        if links is None:
            return
        if self._ring_ref is None:
            self._ring_ref = links.clone()
            self._ring_broken = torch.zeros(self._B, dtype=torch.bool, device=links.device)
        idx = slice(None) if envs_idx is None else envs_idx
        self._ring_ref[idx] = links[idx]
        self._ring_broken[idx] = False

    def _on_episode_start(self, envs_idx) -> None:
        super()._on_episode_start(envs_idx)
        self.keychain_rebase(envs_idx)

    def _track(self) -> None:
        super()._track()
        if self._ring_ref is not None:
            self._ring_broken |= (self._ring_links() != self._ring_ref).any(dim=1)

    def _is_failure(self, obs) -> torch.Tensor:
        out = super()._is_failure(obs)
        return out if self._ring_broken is None else out | self._ring_broken.to(out.device)

    def _get_info(self, obs) -> dict:
        info = super()._get_info(obs)
        if self._ring_broken is not None:
            info["keychain_broken"] = self._ring_broken.clone()
        return info


class _Window:
    """The last n samples of a few per-env channels (a ring buffer), for checks over a final window."""

    def __init__(self, B: int, n: int, device, **dims):
        self.n, self.i = n, 0
        self.buf = {k: torch.zeros(B, n, *((d,) if d else ()), device=device) for k, d in dims.items()}
        self.count = torch.zeros(B, dtype=torch.long, device=device)

    def reset(self, idx) -> None:
        self.count[idx] = 0

    def push(self, **vals) -> None:
        for k, v in vals.items():
            self.buf[k][:, self.i] = v.to(self.buf[k].dtype)
        self.i = (self.i + 1) % self.n
        self.count += 1

    def full(self) -> torch.Tensor:
        return self.count >= self.n


@register_cb_task
class HangObject(_ClosedRing, PickPlaceTask):
    """Hang object: hang the object held in the hand onto an empty hook of the hanging board.

    Variant tokens (website variation "Object geometry / Object type": the website's asset list, ContactBench's
    three simulated rows):

    * ``wrench`` (default; the website's base video): the kit wrench, 113 x 30 x 7.5 mm, 6.7 g, hung by its 10 mm
      hole 53 mm from its centre of mass;
    * ``ruler``: the kit ruler, 137 x 25 x 2 mm, 7.3 g, hung by its 10 mm hole 9.5 mm from one end;
    * ``keychain``: the kit keyring (26 mm, a 2.5 x 2.5 mm split ring) with two copies of kit key 1 threaded on it
      by their bow slots (ContactBench's keychain: one ring, two key-1 keys), hung by the ring.

    Start (the paper's "the object in-hand"; ContactBench's sim picks it up from its bench first): the robot at its
    home pose with the object pinched between the pads, placed there and the fingers closed on it at reset (an
    initial state: nothing joins the object to the hand).  A plate is pinched across its handle (the closing axis
    in its plane, its normal along the approach, the fingertips 1.5-3 mm past its far face) at its centre of
    mass +- 5 mm along its length, turned +- 5 deg about the closing axis, as ContactBench's wrench expert
    pinches it.  The keyring hangs in its own plane from a pinch on its band's flat faces at its side (the closing
    axis along its normal, the band upright between the pads, the fingers beside the ring's opening), its split
    opposite the pinch and both keys resting on the band at its bottom.  The hanging board stands on the table at (0.60, 0.00) m +- (30, 50) mm, its hooks
    pointing at the robot +- 10 deg; its three hooks are empty and any of them will do.

    Collision rebuilt (``derived_variant``, the visual meshes kept): each hook from its real section
    (``hook_board``; the kit's hulls fill the bend and stub with one 14 x 8 mm hull, which no hole fits over), and
    each plate's hole end (``plate_with_hole``; the kit's hulls leave 4.5 / 4.2 mm of the 5 mm hole free, the
    rebuilt pieces 4.93 mm).

    Checks (ContactBench's ``appendix_tasks/_hang_plate.py`` ``hung_on_hook`` and ``hang_keychain.py``), over the
    last 1 s: ``hung_on_hook`` (a plate: in every sample a hook's centre-line crosses the plate's mid-plane less
    than r_hole - 1 mm = 4 mm from the hole's centre, between the gusset and the tip; the board's vertical force on
    it within 15 % of its weight; its lowest point 2 mm above the table; its hole moved under 4 mm peak to peak;
    the plate within 20 deg of vertical) or ``keychain_on_hook`` (the same with the ring: crossing its plane under
    R_ID - 1 mm = 9.5 mm from its centre, the board carrying the whole keychain, its normal within 53 deg of the
    bar, ContactBench's |n_x| >= 0.6), ``keys_still_linked`` (each key's slot and the ring's centre-line have
    linking number +-1) and ``keychain_intact`` (neither key's linking number changed during the episode:
    ``_ClosedRing``); ``released_and_clear`` (no robot contact with the object or the board for 1 s, the grasp
    point 50 mm from the object's centre of mass or the ring's centre); ``robot_stopped``.  ContactBench's
    ``picked_up_from_bench`` and ``real_fingertip_grasp`` check its pick from the bench, which this start (the
    paper's) does not have.
    """

    TASK = "hang_object"
    NAME = "Hang object"
    WEB_ID, PAPER_ID = "09", "9"
    SKILLS = ("Placing under Constraints",)
    SUCCESS_CRITERION = ("The robot movement stops after placing the target object onto a hanging hook. The robot "
                         "should not remain in contact with the task objects.")
    AXES = (HANG_OBJECTS,)
    STAGES = ("a hook through the hole", "on the hook's bar", "the hook carries it", "released and clear")
    BOARD_XY = (0.60, 0.0)       # m
    BOARD_BAND = (0.030, 0.050)  # m, uniform per axis
    BOARD_YAW = 10 * DEG         # about hooks pointing at the robot
    PINCH_BAND = 0.005           # m, the pinch along the plate about its centre of mass
    PINCH_TILT = 5 * DEG         # the plate's turn about the closing axis
    TIP_PAST = (0.0015, 0.0030)  # m, the fingertips beyond the plate's far face
    PINCH_IN = 0.0001            # m per finger: the fingers start this far inside the plate's edges (0.5 N at GRIP_KP)
    WINDOW_S = 1.0               # s, ContactBench's final window (its still phase less 0.2 s)
    SUPPORT_TOL = 0.15           # the board's vertical force within 15 % of the weight
    SWING_MAX = 0.004            # m, the hole's (ring's) peak-to-peak motion over the window
    TILT_TOL = 20 * DEG          # a plate's |tilt - 90 deg|
    CLEAR_MIN = 0.002            # m, the object's lowest point above the table
    AWAY_MIN = 0.050             # m, the grasp point from the object's centre at the end

    RING_TIP_UP = 0.006          # m, the keyring's centre above the pads' tips
    RING_PAD_IN = 0.00175        # m, the pads' inner edges inside the band's centre-line (0.5 mm inside the ring)
    RING_NX_MIN = 0.6            # the hung ring's normal along the bar (ContactBench's |n_x|)
    KEY_GAP = 0.0004             # m, between the two keys on the band
    # the two keys at rest on the pinched ring, in the ring's frame (position (m), wxyz quaternion).  Hung from
    # key_hanging_pose at -90 deg -+ KEY_GAP / 2 off the band's bottom, they started 6.8 deg off hanging plumb, their
    # bows 0.6 mm into each other: they kicked apart and swung for 2 s (4.8 mm in the first 0.5 s).  Baked from that
    # start, the arm held at home: settled 2.5 s with the keys' velocities damped, then 2 s free; from there a 6 s
    # hold, and the keys' mean pose over its last 5 s (cb_settle).
    KEYS_AT_REST = (((-0.0028699, -0.0319531, -0.0000545), (0.496854, -0.470527, 0.509184, -0.521988)),
                    ((0.0029397, -0.0319671, -0.0000066), (0.508072, -0.524457, 0.496681, -0.469165)))

    def __init__(self, *, robot, cameras, sim, render_mode: str | None = None, variant: str = "",
                 seed: int | None = None, **scene_kw):
        if self.resolve_variant(variant)["Object type"] == "keychain":
            self.MAX_COLLISION_PAIRS = 1200      # the keys lie on each other and on the ring at many points
            self.SUBSTEPS = KEYRING_SUBSTEPS     # 1 ms physics: the ring's band (_base module docstring, "Physics")
        super().__init__(robot=robot, cameras=cameras, sim=sim, render_mode=render_mode, variant=variant, seed=seed,
                         **scene_kw)

    @property
    def keychain(self) -> bool:
        return self.chosen["Object type"] == "keychain"

    def _build_scene(self) -> None:
        self.board = self.add_part(hook_board(), pos=(0.6, 0.0, 0.1), yaw=math.pi, fixed=True)
        tok = self.chosen["Object type"]
        if tok == "keychain":
            self.plate = None
            self.obj = self.add_part(cb.variant("keyring"), pos=(0.3, -0.6, 0.02), fixed=False)
            self.keys = [self.add_part(cb.variant("key_1"), pos=(0.35 + 0.06 * i, -0.6, 0.02), fixed=False)
                         for i in range(2)]
            self.hung = [self.obj, *self.keys]
        else:
            self.plate = HANG_PLATES[tok]
            self.obj = self.add_part(plate_with_hole(tok), pos=(0.3, -0.6, 0.02), fixed=False)
            self.hung = [self.obj]

    def task_parts(self) -> list:
        return [*self.hung, self.board]

    def _after_build(self) -> None:
        super()._after_build()
        dev = self.device
        self._win = _Window(self._B, max(1, round(self.WINDOW_S / SAMPLE_DT)), dev, H=3, ok=0, fz=0, low=0,
                            up=0)
        self.weight = 9.81 * sum(float(l.inertial_mass) for p in self.hung for l in p.entity.links)
        self._hole_b = torch.tensor(self.plate["hole"] if self.plate else (0.0, 0.0, 0.0), device=dev)
        poly = hook_polyline()
        self._poly = torch.tensor([[[x, y, z] for x, z in poly] for y in HOOK_YS], device=dev, dtype=torch.float32)

    # ── the start: in the hand ──
    def _grasp_home(self):
        """With the arm at its home pose: the grasp point, the approach and closing axes (world), the fingertips'
        reach past the grasp point, and the finger map (pad face gap = 2 q + c, q per finger)."""
        hand = self.robot.hand_ent
        names = tuple(self.robot.gripper.tactile_links)
        box = [hand.get_link(n).get_AABB().reshape(-1, 2, 3)[0].cpu().numpy() for n in names]
        left, right = box[0].mean(0), box[1].mean(0)
        gp = 0.5 * (left + right)
        c = (right - left) / np.linalg.norm(right - left)
        wrist = self.robot.arm_ctrl._link.get_pos().reshape(-1, 3)[0].cpu().numpy()
        a = gp - wrist
        a = a - c * float(a @ c)
        a = a / np.linalg.norm(a)
        reach = 0.0
        for link in hand.links:
            if not link.geoms:
                continue
            b = link.get_AABB().reshape(-1, 2, 3)[0].cpu().numpy()
            corners = np.array([[b[i, 0], b[j, 1], b[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            reach = max(reach, float(((corners - gp) @ a).max()))
        dof = int(self.robot.gripper.dof)
        q = float(np.abs(hand.get_dofs_position().reshape(-1, hand.n_dofs)[0, -dof:].cpu().numpy()).mean())
        pad_t = min(float(abs((b[1] - b[0]) @ c)) for b in box)
        return gp, a, c, reach, float(np.linalg.norm(right - left)) - 2.0 * q - pad_t

    def _pinch_fingers(self, gap: float) -> None:
        """Set the hand's start (its home joint target, applied by the robot's reset right after the task's) to
        the fingers `PINCH_IN` inside a part `gap` wide."""
        g = self.robot.gripper
        half = max(0.0, (gap - self._gap_c) / 2.0 - self.PINCH_IN)
        hi = g.q_hi.reshape(-1)
        q = torch.tensor([half if float(hi[i]) > 0 else -half for i in range(int(g.dof))], dtype=torch.float32)
        self.robot.hand_ctrl.home_q = q.to(self.robot.hand_ctrl.home_q.device)

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        bx = self.BOARD_XY[0] + r.uniform(-self.BOARD_BAND[0], self.BOARD_BAND[0])
        by = self.BOARD_XY[1] + r.uniform(-self.BOARD_BAND[1], self.BOARD_BAND[1])
        self.place(self.board, (bx, by), math.pi + r.uniform(-self.BOARD_YAW, self.BOARD_YAW), envs_idx=envs_idx)
        self.robot.arm_ctrl._set_home_position_state_only(env_idx=envs_idx)
        gp, a, c, reach, self._gap_c = self._grasp_home()
        (self._place_keychain if self.keychain else self._place_plate)(gp, a, c, reach, envs_idx)
        idx = slice(None) if envs_idx is None else envs_idx
        self._win.reset(idx)

    def _place_plate(self, gp, a, c, reach, envs_idx) -> None:
        """A plate pinched across its handle: its normal along the approach, its long axis across the closing
        axis, turned about the closing axis by up to PINCH_TILT."""
        r, P = self._rng, self.plate
        x_p = P["com_x"] + r.uniform(-self.PINCH_BAND, self.PINCH_BAND)
        tilt = r.uniform(-self.PINCH_TILT, self.PINCH_TILT)
        z = -a
        x = np.cross(c, z)
        ct, st = math.cos(tilt), math.sin(tilt)
        x, z = ct * x + st * z, -st * x + ct * z
        R = np.column_stack([x, c, z])
        mid = gp + a * (reach - r.uniform(*self.TIP_PAST) - P["thick"] / 2)
        o = mid - R @ np.array([x_p, 0.0, 0.0])
        self.place_free(self.obj, o[:2], 0.0, o[2], quat=R_to_quat(R), envs_idx=envs_idx)
        w0, slope = P["half_w"]
        self._pinch_fingers(2.0 * max(w0 + slope * (x_p - 0.013), w0 + slope * (x_p + 0.013)))

    def _place_keychain(self, gp, a, c, reach, envs_idx) -> None:
        """The keyring pinched on its band's flat faces at its side (the band upright between the pads, their inner
        edges RING_PAD_IN inside the band's centre-line, the ring's centre RING_TIP_UP above the pads' tips), so the
        fingers stay beside the ring's opening; it hangs in its plane, its split opposite the pinch, both keys
        at rest side by side on the band at its bottom (KEYS_AT_REST)."""
        hand = self.robot.hand_ent
        b = np.cross(a, c)
        tip = half_w = 0.0                                  # the pads' reach along the approach, half width
        for nm in self.robot.gripper.tactile_links:
            bb = hand.get_link(nm).get_AABB().reshape(-1, 2, 3)[0].cpu().numpy()
            corners = np.array([[bb[i, 0], bb[j, 1], bb[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) - gp
            tip, half_w = max(tip, float((corners @ a).max())), max(half_w, float((corners @ b).max()))
        R = np.column_stack([-b, -a, c])                    # ring frame: +y up, the pinch at -x, the split at +x
        p = gp + a * (tip - self.RING_TIP_UP) - b * (half_w - self.RING_PAD_IN + RING_R)
        self.place_free(self.obj, p[:2], 0.0, p[2], quat=R_to_quat(R), envs_idx=envs_idx)
        for key, (kp, kq) in zip(self.keys, self.KEYS_AT_REST):
            kp, kR = p + R @ np.asarray(kp), R @ quat_to_R(torch.tensor(kq, dtype=torch.float64)).numpy()
            self.place_free(key, kp[:2], 0.0, kp[2], quat=R_to_quat(kR), envs_idx=envs_idx)
        self._pinch_fingers(2.0 * RING_HALF)

    def _reset_tracking(self, envs_idx) -> None:
        super()._reset_tracking(envs_idx)
        if hasattr(self, "_win"):
            self._win.reset(slice(None) if envs_idx is None else envs_idx)

    # ── measured state ──
    def board_frame(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3), (B, 3, 3) the board's body origin and rotation (the hooks point along its +x)."""
        return self.part_pose(self.board)

    def hole(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3) the hole's centre on the plate's mid-plane (the keyring's centre) and (B, 3) the plate's (ring's)
        normal (world)."""
        p, R = self.part_pose(self.obj)
        return p + torch.einsum("bij,j->bi", R, self._hole_b), R[:, :, 2]

    def pierce(self, H: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B,) the least distance from H of a point where a hook's centre-line crosses the plane through H with
        normal n, and (B,) that point's x along the hook (board frame; 9.9 where no centre-line crosses it)."""
        pb, Rb = self.board_frame()
        P = pb[:, None, None] + torch.einsum("bij,kmj->bkmi", Rb, self._poly)        # (B, K, M, 3)
        s = ((P - H[:, None, None]) * n[:, None, None]).sum(-1)                      # (B, K, M)
        sa, sb = s[..., :-1], s[..., 1:]
        cross = sa * sb < 0
        f = torch.where(cross, sa / torch.where(cross, sa - sb, torch.ones_like(sa)), torch.zeros_like(sa))
        pts = P[..., :-1, :] + f[..., None] * (P[..., 1:, :] - P[..., :-1, :])
        off = torch.where(cross, (pts - H[:, None, None]).norm(dim=-1), torch.full_like(sa, 9.9))
        xb = self._poly[None, :, :-1, 0] + f * (self._poly[None, :, 1:, 0] - self._poly[None, :, :-1, 0])
        best, k = off.reshape(self._B, -1).min(dim=1)
        xb = torch.where(best < 9.9, xb.reshape(self._B, -1).gather(1, k[:, None])[:, 0], torch.full_like(best, 9.9))
        return best, xb

    def board_support(self) -> torch.Tensor:
        """(B,) the board's vertical contact force on the hung parts (N)."""
        out = torch.zeros(self._B, device=self.device)
        for p in self.hung:
            c = p.entity.get_contacts(with_entity=self.board.entity)
            if not c or "force_a" not in c:
                continue
            ga = torch.as_tensor(c["geom_a"], device=self.device).reshape(self._B, -1)
            mine = (ga >= p.entity.geom_start) & (ga < p.entity.geom_end)
            f = torch.as_tensor(c["force_b"], device=self.device).reshape(self._B, -1, 3)[..., 2]
            fa = torch.as_tensor(c["force_a"], device=self.device).reshape(self._B, -1, 3)[..., 2]
            f = torch.where(mine, fa, f)
            if "valid_mask" in c:
                f = f * torch.as_tensor(c["valid_mask"], device=self.device).reshape(self._B, -1)
            out += f.sum(dim=1)
        return out

    def lowest(self) -> torch.Tensor:
        """(B,) the hung parts' lowest point above the table (m)."""
        lo = torch.stack([p.entity.get_AABB().reshape(self._B, 2, 3)[:, 0, 2] for p in self.hung], dim=1)
        return lo.to(self.device).amin(dim=1) - TABLE_Z

    def centre(self) -> torch.Tensor:
        """(B, 3) the object's centre for "clear": the plate's centre of mass, the keyring's centre."""
        p, R = self.part_pose(self.obj)
        return p + R[:, :, 0] * (self.plate["com_x"] if self.plate else 0.0)

    def _ring_links(self) -> torch.Tensor | None:
        if not self.keychain:
            return None
        rp, rR = self.part_pose(self.obj)
        return torch.stack([linking_number(rp, rR, *self.part_pose(k), "key_1") for k in self.keys], dim=1)

    def keys_linked(self) -> torch.Tensor:
        """(B,) every key on the ring: its slot and the ring's centre-line have linking number +-1."""
        rp, rR = self.part_pose(self.obj)
        out = torch.ones(self._B, dtype=torch.bool, device=self.device)
        for k in self.keys:
            kp, kR = self.part_pose(k)
            out &= linking_number(rp, rR, kp, kR, "key_1").abs() == 1
        return out

    def _sample(self) -> None:
        H, n = self.hole()
        off, xb = self.pierce(H, n)
        r_in = (RING_R - RING_HALF) if self.keychain else self.plate["r_hole"]
        ok = (off < r_in - 0.001) & (xb >= HOOK_BAR_X0 - 0.001) & (xb <= HOOK_TIP_X)
        fz = self.board_support()
        if self.keychain:      # the ring's normal along the bar
            up = (n * self.board_frame()[1][:, :, 0]).sum(-1).abs() >= self.RING_NX_MIN
        else:                  # the plate vertical
            up = (torch.arccos(n[:, 2].abs().clamp(max=1.0)) - math.pi / 2).abs() < self.TILT_TOL
        self._win.push(H=H, ok=ok, fz=fz, low=self.lowest(), up=up)
        self.reach_stage(1, ok)
        self.reach_stage(2, ok & (xb <= HOOK_BEND_C[0]))
        self.reach_stage(3, ok & (fz > (1.0 - self.SUPPORT_TOL) * self.weight))
        self.reach_stage(4, self.hung_on_hook() & self._released())

    def hung_on_hook(self) -> torch.Tensor:
        """(B,) ContactBench's hung_on_hook (keychain_on_hook) over the last WINDOW_S."""
        b = self._win.buf
        swing = (b["H"].amax(dim=1) - b["H"].amin(dim=1)).amax(dim=1)
        return (self._win.full() & b["ok"].bool().all(dim=1)
                & ((b["fz"].mean(dim=1) - self.weight).abs() < self.SUPPORT_TOL * self.weight)
                & (b["low"].amin(dim=1) > self.CLEAR_MIN) & (swing < self.SWING_MAX)
                & b["up"].bool().all(dim=1))

    def _released(self) -> torch.Tensor:
        away = (self.grasp_point().to(self.device) - self.centre()).norm(dim=-1) > self.AWAY_MIN
        return (self.released_for() >= STILL_S) & away

    def _criteria(self) -> dict[str, torch.Tensor]:
        if self.keychain:
            return {
                "keychain_on_hook": self.hung_on_hook(),
                "keys_still_linked": self.keys_linked(),
                "keychain_intact": self.keychain_intact(),
                "released_and_clear": self._released(),
                "robot_stopped": self.robot_stopped(),
            }
        return {
            "hung_on_hook": self.hung_on_hook(),
            "released_and_clear": self._released(),
            "robot_stopped": self.robot_stopped(),
        }

    def _task_obs(self) -> dict[str, torch.Tensor]:
        out = {"board_pos": self.board.entity.get_pos().reshape(self._B, 3),
               "board_quat": self.board.entity.get_quat().reshape(self._B, 4)}
        for k, p in enumerate(self.hung):
            out[f"object{k}_pos"] = p.entity.get_pos().reshape(self._B, 3)
            out[f"object{k}_quat"] = p.entity.get_quat().reshape(self._B, 4)
        return out


# ── keys on the keyring (01, C02) ───────────────────────────────────────────────────────────────────────────────
RING_R = 0.01175             # m, the kit keyring's centreline radius (ID 21.0, OD 26.0 mm; ContactBench: 11.75 mm)
RING_HALF = 0.00125          # m, half its square 2.5 x 2.5 mm section
KEY_ASSETS = {"key1": "key_1", "key2": "key_2", "key3": "key_3", "fob": "key_fob"}
# each key's ring hole in its body frame (x0, x1, y0, y1; m): the bounding box of the hole in the kit's mesh at
# mid-thickness (its collision hulls leave 4.6 x 9.2, 4.9 x 4.5, 3.8 x 6.1 and 4.2 x 11.3 mm of it free)
KEY_HOLE = {
    "key_1": (-0.02198, -0.01733, -0.00613, 0.00613),
    "key_2": (-0.02165, -0.01665, -0.00249, 0.00249),
    "key_3": (-0.02348, -0.01921, -0.00370, 0.00370),
    "key_fob": (-0.01629, -0.01089, -0.00638, 0.00638),
}
KEY_HALF_T = {"key_1": 0.00125, "key_2": 0.00125, "key_3": 0.00125, "key_fob": 0.003}   # m, half the plate


def ring_loop(p: torch.Tensor, R: torch.Tensor, n: int = 72) -> torch.Tensor:
    """(B, n, 3) the keyring's centreline circle (ContactBench's 72-point loop) for ring poses p (B, 3), R (B, 3, 3)."""
    phi = torch.arange(n, device=p.device, dtype=p.dtype) * (2 * math.pi / n)
    loc = torch.stack([RING_R * torch.cos(phi), RING_R * torch.sin(phi), torch.zeros_like(phi)], dim=-1)   # (n, 3)
    return p[:, None, :] + torch.einsum("bij,nj->bni", R, loc)


def linking_number(ring_p, ring_R, key_p, key_R, asset: str) -> torch.Tensor:
    """(B,) the linking number of the keyring's centreline with a key's ring hole: the signed count of the
    centreline's crossings of the key's mid-plane inside the hole.  The hole is planar, so this is the Gauss
    linking number of the two loops exactly (ContactBench's keys_still_linked integrates it numerically): +-1 for a
    key on the ring, 0 for a loose one.  A crossing elsewhere in the hole's box would put the 2.5 mm band inside the
    key's plate, which contact does not allow."""
    x0, x1, y0, y1 = KEY_HOLE[asset]
    loc = torch.einsum("bji,bnj->bni", key_R, ring_loop(ring_p, ring_R) - key_p[:, None, :])
    nxt = torch.roll(loc, -1, dims=1)
    z0, z1 = loc[..., 2], nxt[..., 2]
    t = (z0 / (z0 - z1).where((z0 - z1).abs() > 1e-12, torch.full_like(z0, 1e-12))).clamp(0.0, 1.0)
    pt = loc + t[..., None] * (nxt - loc)
    hit = ((z0 < 0) != (z1 < 0)) & (pt[..., 0] > x0) & (pt[..., 0] < x1) & (pt[..., 1] > y0) & (pt[..., 1] < y1)
    return (hit.long() * torch.sign(z1 - z0).long()).sum(dim=1)


def key_hanging_pose(ring_p: np.ndarray, ring_R: np.ndarray, asset: str, phi: float, swing: float = 0.0,
                     gap: float = 0.0003) -> tuple[np.ndarray, np.ndarray]:
    """Position and rotation of a key hanging on the ring's band at angle phi (ring frame): its plate across the
    band, the hole's far end (the edge of the bow that carries it) `gap` above the band's top (gravity along -z),
    turned `swing` (rad) about the band, positive outward."""
    x0, x1, _, _ = KEY_HOLE[asset]
    c, s = math.cos(phi), math.sin(phi)
    radial = ring_R @ np.array([c, s, 0.0])
    tangent = ring_R @ np.array([-s, c, 0.0])
    band = ring_p + RING_R * radial
    down = np.array([0.0, 0.0, -1.0])
    down = down - tangent * float(down @ tangent)
    down /= np.linalg.norm(down)
    out = np.cross(tangent, down)
    if float(out @ radial) < 0:
        out = -out
    kx = math.cos(swing) * down + math.sin(swing) * out            # the key's +x: from the bow to the blade tip
    kz = tangent
    ky = np.cross(kz, kx)
    Rk = np.stack([kx, ky, kz], axis=1)
    edge = band - kx * (RING_HALF + gap)                             # the hole's far end rests on the band
    return edge - Rk @ np.array([x0, 0.0, 0.0]), Rk


class _KeychainTask(PickPlaceTask):
    """The kit's keyring and keys as free bodies.  The keyring is the kit's split ring as the CAD draws it (one rigid
    body, its 31 convex pieces): a 2.5 x 2.5 mm steel band, ID 21 / OD 26 mm, whose two ends overlap from -13 to
    +13 deg side by side in its plane, 0.4 mm apart (inner end 10.5-11.55 mm, outer end 11.95-13.0 mm from its
    centre).  A key is on the ring when the band runs through the hole in its bow (``linking_number``); that link
    is held by contact alone, as ContactBench's keychain."""

    MAX_COLLISION_PAIRS = 1200   # thin parts lying on each other touch at many points

    def _add_keychain_parts(self, tokens) -> None:
        self.ring = self.add_part(cb.variant("keyring"), pos=(0.2, -0.5, 0.01), fixed=False)
        self.keys = {t: self.add_part(cb.variant(KEY_ASSETS[t]), pos=(0.25 + 0.06 * i, -0.5, 0.01), fixed=False)
                     for i, t in enumerate(tokens)}

    def task_parts(self) -> list:
        return [self.ring, *self.keys.values()]

    def links(self, tok: str) -> torch.Tensor:
        """(B,) key `tok`'s linking number with the keyring (+-1 on the ring, 0 off it)."""
        rp, rR = self.part_pose(self.ring)
        kp, kR = self.part_pose(self.keys[tok])
        return linking_number(rp, rR, kp, kR, KEY_ASSETS[tok])

    def on_ring(self, tok: str) -> torch.Tensor:
        return self.links(tok).abs() == 1

    def _task_obs(self) -> dict[str, torch.Tensor]:
        out = {"ring_pos": self.ring.entity.get_pos().reshape(self._B, 3),
               "ring_quat": self.ring.entity.get_quat().reshape(self._B, 4)}
        for t, k in self.keys.items():
            out[f"{t}_pos"] = k.entity.get_pos().reshape(self._B, 3)
            out[f"{t}_quat"] = k.entity.get_quat().reshape(self._B, 4)
        return out


RING_KEYS = ("key1", "key2", "key3", "fob")      # the keys on the keychain, in the order a count takes them
TARGET_KEYS = Axis("Object geometry", {t: KEY_ASSETS[t] for t in RING_KEYS}, "key1",
                   {"key1": "Key 1", "key2": "Key 2", "key3": "Key 3", "fob": "Key fob"})
KEY_COUNTS = Axis("Number of objects", {"n2": 2, "n4": 4}, "n4", {"n2": "2 keys", "n4": "4 keys"})


def _qmul(a, b) -> tuple[float, float, float, float]:
    """wxyz quaternion product a * b."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


# rest poses of the keychain on the table, baked by dropping it (the ring level, the keys hanging off its band at
# angles 90 deg apart with n4, 180 deg with n2, turned out and rolled 15-25 deg, each given a 3-5 rad/s spin about
# its length 0.4 s in so that none is left balanced on its edge) and letting it settle for 4 s: every key stayed
# linked, the parts at rest at the end, and every key has a pinch clear of the other parts.  Per part: its position
# from the pile's centre (z above the table) and its wxyz quaternion
KEYCHAIN_PILES = {
    2: (
        {"ring": ((-0.00284, 0.0016, 0.00693), (0.96602, 0.04016, 0.24689, 0.06515)),
         "key1": ((0.01551, 0.02529, 0.0028), (0.87897, -0.1098, -0.02581, 0.46335)),
         "key2": ((-0.01266, -0.02688, 0.00419), (0.16274, -0.48455, 0.84696, -0.14626))},
        {"ring": ((-0.0012, 0.00196, 0.00698), (0.96659, 0.17223, 0.18496, 0.04282)),
         "key1": ((0.02634, 0.01442, 0.00296), (0.95842, -0.09665, 0.01021, 0.2683)),
         "key2": ((-0.02514, -0.01638, 0.00418), (0.11432, -0.22462, 0.94974, -0.18565))},
    ),
    4: (
        {"ring": ((-0.00065, -0.00408, 0.00972), (0.91828, -0.08805, 0.38323, -0.0464)),
         "key1": ((0.01325, 0.02193, 0.00294), (0.82514, -0.11518, -0.0409, 0.55155)),
         "key2": ((-0.01145, 0.02178, 0.00429), (0.42244, -0.124, -0.12083, 0.8897)),
         "key3": ((-0.02067, -0.02695, 0.00978), (0.34058, -0.1683, 0.68658, -0.61991)),
         "fob": ((0.01953, -0.01268, 0.00327), (0.00435, -0.9987, 0.04977, 0.00978))},
        {"ring": ((-0.00278, -0.00333, 0.00894), (0.93566, 0.12627, 0.32709, -0.04018)),
         "key1": ((0.02425, 0.00745, 0.00255), (0.97257, -0.08357, 0.01014, 0.21684)),
         "key2": ((0.00307, 0.02455, 0.00426), (0.66795, -0.18333, -0.10809, 0.71313)),
         "key3": ((-0.03227, -0.00503, 0.00963), (0.11446, 0.0775, 0.62097, -0.77155)),
         "fob": ((0.00773, -0.02363, 0.00328), (0.01253, -0.90264, 0.43021, 0.00078))},
    ),
}


@register_cb_task
class GraspTargetKeyFromKeychain(_ClosedRing, _KeychainTask):
    """Grasp target key from keychain: single out the specified key of the keychain lying on the table and hold it,
    alone, in the gripper.

    Variant tokens (website variations "Object geometry" and "Number of objects"; neither is enumerated, the
    website's assets are key 1, key 2, key 3 and the key fob on the keyring):

    * the target, ``key1`` (default), ``key2``, ``key3`` or ``fob``: the kit's four keys (the fob is the kit's key
      fob, 38.5 x 31 x 6 mm);
    * the keys on the ring, ``n4`` (default): all four, the website's keychain; ``n2``: key 1 and key 2, as many as
      ContactBench's simulated keychain carries (two keys).  A count takes the keys in the order key 1, key 2,
      key 3, fob, so ``key3`` and ``fob`` exist only with ``n4`` (``valid_combination``).

    Start: the keychain lies at rest on the table, its centre at (0.50, 0.00) m +- 75 mm (the paper's 0.15 m
    square) at any yaw, in one of two rest poses per count baked by dropping it and letting it settle
    (``KEYCHAIN_PILES``): the keys fanned out round the ring, their bows over each other, the ring leaning on them
    30-45 deg and one key of the four on its edge against it.  The keyring is the kit's split ring as its CAD draws
    it (``_KeychainTask``); the keys stay on it by contact alone.  The start is handed over at rest by the bin tasks'
    rule (bins.py ``START_REST``; here ``_start_at_rest``): the keychain laid down, the arm held at home, the scene
    runs until no point of any part moved more than 0.5 mm in any of the last eight 0.5 s windows and those windows
    sum to less than 2 mm, at most 15 s per start, up to 5 starts drawn; the info reports it (``start_settle_s``,
    ``start_tries``, ``start_sum_mm``, ``start_window_mm``, ``start_still``, ``start_fallback``).  From the reset
    until the robot first touches the keychain its parts' free joints carry extra damping, as C03's keychain
    (``CHAIN_LIN_DAMPING``, ``_condition_chain``); the starts are drawn and judged with it on.  In a batch the
    damping and its switch are per env.  A reset of some envs of a batch lays their keychains as drawn, without the
    settle (stepping the scene would run the other envs'; their info reports no start tried), and with the
    conditioning on from that reset until their robots first touch them.

    Checks (the criterion "only the specified target key stably grasped within the robot end-effector", in the
    style of ContactBench's pick_up_object_on_platform and hang_keychain checks): ``target_stably_grasped`` (over
    the last 1.5 s both fingers on the target with more than 0.5 N in 95 % of the samples and it moved less than
    2 mm relative to the grasp point), ``only_target_in_hand`` (no other key and not the ring touched the robot in
    those 1.5 s), ``target_lifted`` (the target 30 mm above where it lay and off the table: held, not pinned),
    ``keys_still_on_ring`` (every key's linking number with the ring is +-1), ``keychain_intact`` (no key's
    linking number changed during the episode: ``_ClosedRing``) and ``robot_stopped``.
    """

    SUBSTEPS = KEYRING_SUBSTEPS  # 1 ms physics: at 2 ms a key can pass through the ring's band (_base, "Physics")

    TASK = "grasp_target_key_from_keychain"
    NAME = "Grasp target key from keychain"
    WEB_ID, PAPER_ID = "01", "1"
    SKILLS = ("Grasping from Clutter", "Grasping Thin or Small Objects")
    SUCCESS_CRITERION = ("The robot movement stops with only the specified target key stably grasped within the robot "
                         "end-effector.")
    AXES = (TARGET_KEYS, KEY_COUNTS)
    STAGES = ("target key pinched alone", "target key lifted off the table", "target key held stably")
    PILE_XY = (0.50, 0.0)        # m, the pile's nominal centre (robot base frame)
    PILE_BAND = 0.075            # m, uniform per axis (the paper's 0.15 m square)
    LIFT_MIN = 0.030             # m (ContactBench's lifted_off_platform)
    # the start is handed over at rest, by the bin tasks' START_REST rule (bins.py): the keychain laid down from its
    # pile, the arm held at home, the scene runs in REST_WATCH_S windows until each of the last REST_WINDOWS windows
    # moved no point of any part (the ring's and the keys' collision hulls) more than REST_WINDOW and those windows'
    # largest motions sum to less than REST_SUM, at most REST_MAX_S per start; a start that does not pass is drawn
    # again, up to REST_TRIES starts, and if none passes the one closest to passing is drawn once more and handed
    # over, flagged (``_start_at_rest``).  As laid down, without the conditioning below, the start moved: in its first
    # 4 s with the arm at home a point of a part moved up to 0.60 mm in a 0.5 s window and up to 2.76 mm summed over
    # the 4 s (seeds 0-2 and 100-105 of both counts: 18 starts, each the same in every variant of its count; over
    # 0.5 mm in 3 of them); with the conditioning up to 0.42 and 2.15 mm.  Every start passed on its first draw, after
    # 4.0-5.5 s
    REST_WATCH_S = 0.5           # s per window (bins.py STILL_WATCH_S)
    REST_WINDOW = 0.0005         # m, the largest motion of any point of any part in each window
    REST_SUM = 0.002             # m, those largest motions summed over the last REST_WINDOWS windows
    REST_WINDOWS = 8             # windows (4 s)
    REST_MAX_S = 15.0            # s per start drawn
    REST_TRIES = 5               # starts drawn before the fallback
    # the keychain's conditioning until the robot first touches it (UnlockAndOpenDoor's, doors.py): from the reset
    # until the first contact of the arm or the hand with the ring or a key, every keychain part has extra dof damping
    # (CHAIN_LIN_DAMPING on its free joint's translation, CHAIN_ANG_DAMPING on its rotation); at the first contact it
    # goes back to as built for the rest of the episode.  The starts are drawn and judged with it on.  In a batch it
    # is per env: an env's keychain is damped from that env's reset to that env's robot's first touch.  In a 4 s hold
    # right after the start with the arm at home (those seeds in every variant: 54 runs; a start's runs differ from
    # variant to variant), with it no point of a part moved more than 0.49 mm in a 0.5 s window (key3-n4 seed 2) and
    # at most 2.08 mm summed over the 4 s (fob-n4 seed 2, over REST_SUM); without it up to 0.55 mm (fob-n4 seed 1,
    # the one run over 0.5 mm) and 2.49 mm (key3-n4 seed 0).  It does not hold the friction pyramid's slow creep (at
    # 1 mm/s the damping is 50 uN): with it three of the four n4 runs of seed 2 still moved 1.54-2.08 mm summed over
    # the hold.  Switched off at the end of that hold, as at a first touch, the keychain moved 0.001-0.46 mm in the
    # next 0.5 s (key2-n2 seed 0 the most); key1-n2 seed 105, still until then, slipped 0.52 mm 1.0-1.5 s after it,
    # as built
    CHAIN_LIN_DAMPING = 0.05     # N.s/m
    CHAIN_ANG_DAMPING = 5e-6     # N.m.s/rad
    BATCH_DOFS_INFO = True       # n_envs > 1: dof damping per env (the conditioning's switch is per env)

    @classmethod
    def valid_combination(cls, chosen: dict[str, str]) -> bool:
        return RING_KEYS.index(chosen["Object geometry"]) < KEY_COUNTS.values[chosen["Number of objects"]]

    def _build_scene(self) -> None:
        self._add_keychain_parts(RING_KEYS[:int(self.value("Number of objects"))])
        self.target = self.keys[self.chosen["Object geometry"]]

    def _after_build(self) -> None:
        super()._after_build()
        dev = self.device
        self._held = _HeldWindow(self._B, round(HOLD_S / SAMPLE_DT), dev)
        self._start_z = torch.zeros(self._B, device=dev)
        self._other_touch = torch.zeros(self._B, device=dev)
        # every part's collision-hull vertices in its body frame: the start's motion is the largest motion of any of
        # them (the point of a rigid body that moves most is a vertex of one of its hulls)
        self._hull = []
        for part in self.task_parts():
            p, rot = self.part_pose(part)
            v = part.entity.get_verts().reshape(self._B, -1, 3)[0].to(dev)
            self._hull.append((v - p[0]) @ rot[0])
        self.start_report = {}
        self._start_info = {k: torch.zeros(self._B, dtype=t, device=dev) for k, t in (
            ("start_settle_s", torch.float32), ("start_tries", torch.int32), ("start_sum_mm", torch.float32),
            ("start_window_mm", torch.float32), ("start_still", torch.bool), ("start_fallback", torch.bool))}
        # the conditioning's switch: the keychain's dofs as built, which geoms are the keychain's and the robot's
        self._chain_ents = [p.entity for p in self.task_parts()]
        self._chain_damp_built = [e.get_dofs_damping().clone() for e in self._chain_ents]
        n_geoms = int(self.scene.rigid_solver.n_geoms)
        self._geom_chain = np.zeros(n_geoms, bool)
        for e in self._chain_ents:
            self._geom_chain[e.geom_start:e.geom_end] = True
        self._geom_robot = np.zeros(n_geoms, bool)
        for e in {id(e): e for e in (self.robot.arm_ent, getattr(self.robot, "hand_ent", None)) if e}.values():
            self._geom_robot[e.geom_start:e.geom_end] = True
        self._conditioned = torch.zeros(self._B, dtype=torch.bool, device=dev)
        self._drawing = False

    def _condition_chain(self, on: bool, envs_idx=None) -> None:
        """The keychain's conditioning on, or its dofs' damping back to as built.

        In the envs given (all of them: None): CHAIN_LIN_DAMPING and CHAIN_ANG_DAMPING on the parts' free joints, or
        the damping they were built with.  In a batch the dofs' damping is per env (BATCH_DOFS_INFO); a single env's
        is the scene's.
        """
        batched = self.n_envs > 1
        for e, built in zip(self._chain_ents, self._chain_damp_built, strict=True):
            d = built.clone()
            if batched and envs_idx is not None:
                d = d[envs_idx]
            if on:
                d[..., :3], d[..., 3:] = self.CHAIN_LIN_DAMPING, self.CHAIN_ANG_DAMPING
            if batched:
                e.set_dofs_damping(d, envs_idx=envs_idx)
            else:
                e.set_dofs_damping(d)
        self._conditioned[slice(None) if envs_idx is None else envs_idx] = on

    def _robot_touches_chain(self) -> torch.Tensor:
        """(B,) whether the arm or the hand touches the ring or a key in each env.

        Read from the collider's contacts of the last step.
        """
        col = self.scene.rigid_solver.collider
        n = np.asarray(col._collider_state.n_contacts.to_numpy()).reshape(-1)[:self._B].astype(int)
        hit = np.zeros(self._B, bool)
        if n.max(initial=0) > 0:
            c = col.get_contacts(as_tensor=True, to_torch=True, keep_batch_dim=True)
            ga = c["geom_a"].reshape(self._B, -1).cpu().numpy().astype(int)
            gb = c["geom_b"].reshape(self._B, -1).cpu().numpy().astype(int)
            pair = (self._geom_chain[ga] & self._geom_robot[gb]) | (self._geom_chain[gb] & self._geom_robot[ga])
            hit = (pair & (np.arange(ga.shape[1])[None, :] < n[:, None])).any(axis=1)
        return torch.as_tensor(hit, device=self.device)

    def _scene_step_with_robot_hooks(self) -> None:
        # the conditioning switched off in an env at its robot's first touch; not looked for while a start is drawn
        # (the arm at home; the contacts of the step before a reset's first draw are the last episode's)
        cond = getattr(self, "_conditioned", None)
        if cond is not None and not self._drawing and bool(cond.any()):
            off = self._robot_touches_chain() & cond
            if bool(off.any()):
                self._condition_chain(on=False, envs_idx=None if self.n_envs <= 1 else off.nonzero().reshape(-1))
        super()._scene_step_with_robot_hooks()

    def _reset_task(self, envs_idx) -> None:
        idx = slice(None) if envs_idx is None else envs_idx
        self._condition_chain(on=True, envs_idx=None if self.n_envs <= 1 else envs_idx)
        if envs_idx is None or self.n_envs <= 1:
            self.start_report = rep = self._start_at_rest()
            # the episode starts after the settle: its contact and stillness tracking, the wrist force peaks and the
            # stages as they were before it
            self._reset_tracking(None)
            self._peak_force[:] = 0.0
            self._peak_raw[:] = 0.0
            self._wrist_buf[:] = 0.0
            self._stage[:] = 0
            vals = {k: rep[k] for k in self._start_info}
        else:   # a reset of some envs of a batch: laid down as drawn, conditioned (stepping would run the other envs')
            self._lay_keychain(envs_idx)
            vals = dict.fromkeys(self._start_info, 0)
        for k, v in vals.items():
            self._start_info[k][idx] = v
        self._start_z[idx] = self.part_pose(self.target)[0][idx, 2]

    def _lay_keychain(self, envs_idx) -> None:
        """Lay the keychain on the table: one of its count's piles, its centre and yaw drawn from self._rng."""
        r = self._rng
        piles = KEYCHAIN_PILES[len(self.keys)]
        pile = piles[int(r.integers(len(piles)))]
        x = self.PILE_XY[0] + r.uniform(-self.PILE_BAND, self.PILE_BAND)
        y = self.PILE_XY[1] + r.uniform(-self.PILE_BAND, self.PILE_BAND)
        yaw = r.uniform(-math.pi, math.pi)
        c, s = math.cos(yaw), math.sin(yaw)
        for name, part in [("ring", self.ring), *self.keys.items()]:
            (px, py, pz), q = pile[name]
            self.place_free(part, (x + c * px - s * py, y + s * px + c * py), 0.0, TABLE_Z + pz,
                            quat=_qmul(yaw_quat(yaw), q), envs_idx=envs_idx)

    def _start_at_rest(self) -> dict:
        """The bin tasks' ``_start_at_rest`` (bins.py) for the keychain.

        Lay it down and run it with the arm at home until it passes (``_settle_draw``).  A start that does not pass
        within REST_MAX_S is drawn again (drawing on from the episode's generator, so the same seed draws the same
        starts), up to REST_TRIES starts.  If none passes, the one with the lowest score is drawn once more (the
        generator set back to where that draw began), runs its REST_MAX_S again and is handed over as it is: the
        reset always returns a start.  The report has the bin tasks' keys: ``start_tries`` (starts drawn, the repeat
        not counted), each one's settle time and final sum (``start_tries_s``, ``start_tries_sum_mm``), and for the
        start handed over its settle time (``start_settle_s``), the sum and the largest of its last REST_WINDOWS
        windows (``start_sum_mm``, ``start_window_mm``), every window (``start_win_mm``), whether it passed
        (``start_still``) and whether it is the fallback (``start_fallback``, with the draw it repeats in
        ``start_redrawn``); and every start's windows (``start_tries_win_mm``).
        """
        times, sums, tries_win, best, rep = [], [], [], None, {}
        for k in range(self.REST_TRIES):
            began = self._rng.bit_generator.state
            score, ran, wins = self._settle_draw()
            times.append(round(ran, 2))
            sums.append(round(sum(wins[-self.REST_WINDOWS:]) * 1e3, 3))
            tries_win.append([round(w * 1e3, 3) for w in wins])
            if score < 1.0:
                break
            if best is None or score < best[0]:
                best = (score, began, k)
        else:
            self._rng.bit_generator.state = best[1]
            score, ran, wins = self._settle_draw()
            rep["start_redrawn"] = best[2]
        last = wins[-self.REST_WINDOWS:]
        rep.update({"start_tries": len(times), "start_tries_s": times, "start_tries_sum_mm": sums,
                    "start_settle_s": round(ran, 2), "start_sum_mm": round(sum(last) * 1e3, 3),
                    "start_window_mm": round(max(last, default=0.0) * 1e3, 3),
                    "start_win_mm": [round(w * 1e3, 3) for w in wins], "start_still": bool(score < 1.0),
                    "start_fallback": "start_redrawn" in rep, "start_tries_win_mm": tries_win})
        return rep

    def _settle_draw(self) -> tuple[float, float, list[float]]:
        """One start for ``_start_at_rest``, run until it passes or for REST_MAX_S.

        The arm put at home (the robot's reset, which sets its drives' targets there) and the keychain laid down
        (``_lay_keychain``), then the scene run in REST_WATCH_S windows, the arm's target left where the reset put
        it, until the last REST_WINDOWS windows pass (no point of any part moved more than REST_WINDOW in any of
        them, and their largest motions sum to less than REST_SUM), at most REST_MAX_S.  Returns its score (the
        larger of the largest of the last windows over REST_WINDOW and their sum over REST_SUM: under 1 passes), how
        long it ran (s) and each window's largest motion (m).
        """
        self.robot.reset()
        self._lay_keychain(None)
        n = max(1, round(self.REST_WATCH_S / self.SIM_DT))
        prev, wins, ran, score = self._hull_world(), [], 0.0, math.inf
        arm_to, self._arm_to = getattr(self, "_arm_to", None), None
        self._drawing = True
        while ran < self.REST_MAX_S - 1e-9:
            for _ in range(n):
                self._scene_step_with_robot_hooks()
            ran += self.REST_WATCH_S
            now = self._hull_world()
            wins.append(max(float((b - a).norm(dim=-1).max()) for a, b in zip(prev, now, strict=True)))
            prev = now
            if len(wins) >= self.REST_WINDOWS:
                last = wins[-self.REST_WINDOWS:]
                score = max(max(last) / self.REST_WINDOW, sum(last) / self.REST_SUM)
                if score < 1.0:
                    break
        self._arm_to = arm_to
        self._drawing = False
        return score, ran, wins

    def _hull_world(self) -> list[torch.Tensor]:
        """Every part's collision-hull vertices in the world now, (B, n, 3) each (``_after_build``)."""
        out = []
        for part, loc in zip(self.task_parts(), self._hull, strict=True):
            p, rot = self.part_pose(part)
            out.append(torch.einsum("nj,bij->bni", loc, rot) + p[:, None, :])
        return out

    def _ring_links(self) -> torch.Tensor:
        return torch.stack([self.links(t) for t in self.keys], dim=1)

    def _get_info(self, obs) -> dict:
        info = super()._get_info(obs)
        # the episode's start (``_start_at_rest``), as the bin tasks report theirs
        info.update({k: v.clone() for k, v in self._start_info.items()})
        return info

    def _reset_tracking(self, envs_idx) -> None:
        super()._reset_tracking(envs_idx)
        if hasattr(self, "_held"):
            idx = slice(None) if envs_idx is None else envs_idx
            self._held.reset(idx)
            self._other_touch[idx] = 0.0

    def others(self) -> list:
        return [p for p in self.task_parts() if p is not self.target]

    def lifted(self) -> torch.Tensor:
        p, _ = self.part_pose(self.target)
        return (p[:, 2] - self._start_z >= self.LIFT_MIN) & (self.contact(self.target, self.G_WORLD) < CONTACT_FREE_N)

    def _sample(self) -> None:
        fl, fr = self.finger_forces(self.target)
        loaded = (fl > 0.5) & (fr > 0.5)
        p, _ = self.part_pose(self.target)
        self._held.push(loaded, p - self.grasp_point().to(self.device))
        touch = self.robot_on(self.others()) > CONTACT_FREE_N
        self._other_touch = torch.where(touch, self.episode_time(), self._other_touch)
        alone = loaded & ~touch
        up = self.lifted()
        self.reach_stage(1, alone)
        self.reach_stage(2, alone & up)
        self.reach_stage(3, up & self._held.stable() & (self.episode_time() - self._other_touch >= HOLD_S))

    def _criteria(self) -> dict[str, torch.Tensor]:
        linked = torch.ones(self._B, dtype=torch.bool, device=self.device)
        for t in self.keys:
            linked &= self.on_ring(t)
        return {
            "target_stably_grasped": self._held.stable(),
            "only_target_in_hand": self.episode_time() - self._other_touch >= HOLD_S,
            "target_lifted": self.lifted(),
            "keys_still_on_ring": linked,
            "keychain_intact": self.keychain_intact(),
            "robot_stopped": self.robot_stopped(),
        }


@register_cb_task
class AddKeysToKeyring(_KeychainTask):
    """Add keys to keyring: thread the four loose keys onto the split ring, which a holder keeps raised on its edge,
    until each hangs on it, then take the ring with its keys out of the holder and set it on the table (website C02,
    paper C2.2).  The paper reports no robot results for this task (it is not one of its six experiment tasks) and
    ContactBench does not simulate it.

    The start.  The paper's: "A keyring and several keys are scattered around the workspace."  The keys are scattered
    on the kit's platform (task 06's), which stands on a plain box (``platform_riser``) so that its sheet is 120 mm
    over the table, at PLAT_XY with its open edge (the middle 194 mm of an edge, without the printed frame) toward
    the robot's side.  Each key has its own lane along that edge (the lanes in a random order, LANE_GAP apart and
    LANE_EDGE inside the open stretch, the slack shared out at random between them and the stretch's ends), its
    blade toward the edge within KEY_YAW, its tip TIP_IN in from the edge, face up or face down.  The riser is there
    for the hand: a key on the sheet can be taken only by its overhang, pinched on its faces from the side with the
    closing axis vertical, and the hand's collision geometry reaches 100.4 / 104.0 mm either way along that axis
    about the grasp point, more than the kit's sheet stands over the table (53.7 mm).  The ring is not scattered: it
    starts in its holder (below), its coils closed and no key on it.

    The holder.  The paper's ring lies loose.  A split ring takes a key only between its coils: the key's plate goes
    in under the top coil's free end and is pushed round the passage while something keeps the ring still, and the
    key hangs on the ring only once it is past the bottom coil's end, which it cannot pass while the ring lies on
    the table.  One parallel gripper, holding the key, can do neither.  The paper fixes objects with a Velcro board
    (Sec. V-A):

        "To hold objects at their sampled poses, we use a 24 inch by 24 inch acrylic board covered with hook-side
        Velcro. We apply loop-side Velcro to task-relevant objects (assembly block with screws, outlet, door,
        storage bin with utensils, platform) so they can be fixed at any location on the board. This method of
        fixing objects in the workspace also lets a single robot arm perform tasks that would otherwise require a
        second arm to stabilize the object."

    The keyring is not in that list.  The holder (``ring_holder``) is the second hand, as the quote's last sentence
    has the board be, fixed to the base.  The ring's centre is HOLD_H over HOLD_XY; its axis points toward the
    robot's side, -x turned HOLD_FACE about z (the heading uniform within HOLD_FACE_DEG of that), tilted HOLD_TILT up
    (its face up toward the hand); ring angle HOLD_LOW, in the window, is at the bottom, where keys hang.  The pose
    is chosen so that a key's turn round the passage is mostly a turn of the arm's last joint.  The holder holds the
    ring by contact alone, on its bottom coil, which it clamps across its width at both sides of the ring: over each
    arc of CLIP_ARCS (64-116 deg round the ring on one side, 244-312 deg on the other, two arcs end to end on each)
    a sprung jaw on the coil's outer edge presses in and one on its inner edge presses out (``jaw_list``).  Each jaw
    is on a radial slide whose rest is CLIP_PRE inside the coil's edge; a jaw CLIP_REF deg long has CLIP_K, CLIP_MASS
    and CLIP_DAMP (about critical), and each jaw's scale with its arc, so that seated every jaw presses the coil with
    the same 0.5 N per deg of arc (CLIP_K * CLIP_PRE / CLIP_REF: 13 N on a 26 deg arc, 17 N on a 34 deg one).  A jaw
    off the coil stops CLIP_IN_FREE (inner) or CLIP_OUT_FREE (outer) past the coil's edge, and backs away from it
    1 mm at most.  Each jaw is convex pieces at most CLIP_PIECE deg long along its arc: the jaws' contacts are soft
    (about 0.12 mm per N), and a jaw of one piece sank 0.3-0.5 mm into the coil, where the contact's normal turned
    along the ring's axis and pushed the ring out.  The jaws stop CLIP_Z short of the coils' meeting face, so that a
    key's bow clears them in the passage.  Behind the bottom coil a back plate BACK_GAP off it from its end round
    the passage to BACK_SHORT short of the free end, on pads (PAD_DEG wide, about every PAD_EVERY), none of it
    within TOP_GAP_DEG of the ring's top (where the hand takes the ring at the end); and a vertical post behind the
    ring, from the table up to a bar that joins it to the back plate behind the ring's centre.  All of it is
    rubber-faced (HOLD_FRICTION).  Nothing of the holder touches the wire's one strand (the window, below): a hung
    key slides along it freely.  Measured over 110 starts (seeds 0-109), the eight jaws press the coil with 114-118 N
    in all and the ring sits within 0.05 mm and 0.05 deg of its pose.  The ring is a free body: pinched at its top
    and pulled out of the jaws along its axis it comes away with its keys, but not at every heading: with the four
    keys hung on it, 30 deg below HOLD_FACE the second 6 mm pull freed it (13 N at the hand); at HOLD_FACE and 30
    deg above, three pulls (peaks 18 and 12 N) left it in the jaws, turned 34 and 42 deg about the jaws' line.  The
    push round the passage tilts the ring in its holder: the key's drag on the top coil turns it about the jaws'
    line, an end jaw of the 64-90 deg arc (jaw 0 or 4) leaves the coil at about 1.1 deg, and at about 2.2 deg the
    jaws of the 278-312 deg arc (3 and 7) let go together (the expert's measured limit).

    The ring.  The kit's keyring is a closed 2.5 x 2.5 mm band (ID 21.0, OD 26.0 mm) with an S-shaped slit narrower
    than any key's plate: no key passes it.  It stands for a steel split ring, two coils of 2.5 x 0.8 mm flat wire
    (1.6 mm high, inside the CAD's 2.5 mm) with the top coil sprung onto the bottom one, and ``split_ring`` rebuilds
    it so: the bottom coil (from its end at END_B_DEG round to the crossover) and the crossover (climbing one wire
    thickness from -CROSS_DEG to +CROSS_DEG) as the ring's body, and the top coil (from its root on the crossover
    round to its free end at END_A_DEG) as a child body on a slide along the ring's axis.  The top coil's last
    OPEN_DEG are bent up, as a ring opener leaves a split ring: a half cosine up to OPEN_GAP at the free end, whose
    underside is bevelled (BEVEL).  The MOUTH_DEG between the free end and the crossover is the mouth, where a key
    goes in (the fob's 6 mm plate spans 29 deg of it).  The passage between the coils runs from the free end round
    to the bottom coil's end, 260 deg (clockwise seen from the top coil's side), and a key's depth is how far its
    bridge (the strip between its hole and its bow's end, KEY_BRIDGE) is into it.  Past the bottom coil's end the
    wire is one strand (the top coil, the crossover, the bottom coil in the mouth) back to the free end: the window,
    POCKET_DEG + 2 CROSS_DEG + MOUTH_DEG = 100 deg, where keys hang.  The coils keep the kit's friction (0.5).

    The spring.  The slide's stiffness is the top coil's end load over its lift, by Castigliano for a circular arc
    clamped at one end under an end load normal to its plane (bending about the wire's width, and torsion):

        delta / P = R^3 (I1 / EI + I2 / GJ),   I1 = phi/2 - sin(2 phi)/4,   I2 = 3 phi/2 - 2 sin(phi) + sin(2 phi)/4

    with R = 11.75 mm, phi = 310 deg (the top coil's arc, END_A_DEG - ROOT_DEG), EI = E b h^3 / 12 = 200 GPa x
    0.107 mm^4 = 21 300 N mm^2 and GJ = G b h^3 (1/3 - 0.21 h/b) = 80 GPa x 0.341 mm^4 = 27 300 N mm^2 (b = 2.5,
    h = 0.8 mm): 1.276 N/mm, so COIL_K = 1275 N/m, with no preload (the coils at rest just touch).  COIL_MASS is one
    coil of steel and COIL_DAMP about twice critical.  The slide lifts the whole top coil, one lift for every key on
    it.  A real coil bends instead, stiffer toward its root since less arc is left behind the load: by the same
    formula its stiffness is 1.28 N/mm at the free end, 2.3 N/mm 120 deg into the passage, 5.0 at 180 deg, 12 at
    220 deg and 63 N/mm at the passage's end.  The lumped slide's 1.28 N/mm everywhere makes the deep passage far
    easier than a real ring's.

    Checks, from MEASURED state.  The ring's wire is two closed loops (``wire_loops``): each coil over the passage,
    then the window's one strand.  A key is on the ring when its hole links both (``loop_linking``, |linking
    number| 1 with each): it hangs on the whole wire, both coils or the window's one strand, as a key on a keychain
    does; a key still in the passage, its bridge between the coils, links only the top coil's loop.
    ``all_keys_on_ring``; ``ring_out_of_holder``, the ring and the keys touching nothing of the holder;
    ``chain_resting_on_table``, the ring and every key at most REST_H above the table and still (moved less than
    STAY_DP and STAY_DEG, the robot off them) for STILL_S; ``released_and_clear``, the robot off every part for
    STILL_S and its grasp point AWAY_MIN from the ring's centre; ``robot_stopped``.  Stages: one to four keys on the
    ring, the chain on the table, the robot clear.

    Conditioning.  Three settings differ from the other pick-and-place tasks, each for a measured reason (28 keys
    placed on the sheet, seeds 0-2 and 100-103, the robot still for 120 steps; a key counts as launched if it rose
    more than 1 mm, moved 2 mm or turned 5 deg):

    - Genesis's multi-contact is off (MULTI_CONTACT), in this task only.  With it on, the sheet launched 23 of the
      28 keys (rises up to 28 mm, flips; on three sphere supports instead of the sheet, 8 of 28, two of them off
      the supports), and 10 of some 45 grip and threading runs ended in invalid constraint forces (1 of 27 with it
      off).  With it off, 5 of 28 were launched, every one the fob lying face down, and the side face pinch holds
      the fob at 3 N.
    - The fob's top plate (its hulls key_fob_c00 and key_fob_c01) is cut into convex pieces at most 10.5 mm along
      its x and y (``key_pieces``, PIECES).  Face down the fob lies on that plate, and with one contact per pair of
      convex pieces the plate rocked on the sheet (the 5 launched above).  Cut, 1 of 28 keys was launched (key 1: a
      2.1 mm hop).  The pieces are the same solid; the fob keeps the kit's mass and inertia.  The rule: a kit hull
      is cut only where one contact per pair fails a measured check, and only the fob's top plate does.  Keys 1-3
      are the kit's.
    - Genesis runs at float64 in this task (PRECISION), and its precision is fixed per process: make the task with
      ``sim=SimOptions(precision="64")`` in a process whose Genesis is not started yet (the expert's command line
      starts it so); the task refuses a process running Genesis at float32.  At float32, with the holder's jaws in
      the scene (its first design, four jaws on the coil's outer edge), the solve's float32 floor launched 23 of the
      28 keys (rises up to 53 mm), and 9 of 72 holds of the ring (2-8 N on it, 24 directions at three headings) blew
      up: each time a key at rest on the sheet, under contacts of 0.002-0.04 N, was sent to 5-320 rad/s in one 2 ms
      step and its spin diverged 30-440 ms later.  At float64 none of the 28 was launched (the largest rise 0.0 mm)
      and all 72 held (at most 0.19 mm, 0.07 deg); the wall time per step is within 3% of float32's.  The
      observations are every task's, float32 as the spaces declare (``_make_obs``).  The multi-contact and fob
      counts above are float32's, measured before the holder.

    Horizon: HORIZON = 15240 control steps (762 s at 20 Hz), 1.5 times the expert's time for the whole task, which
    no run finishes, so it is estimated from its parts: key 1, slid, taken and threaded, took 107-108 s on the two
    dev seeds it threaded on (110-111 s with its let-go), the way home before each later key 4.3 s, and the ring
    off 51 s with the four keys hung: 4 x 111 + 3 x 4.3 + 51 = 507.9 s at most.
    """


    TASK = "add_keys_to_keyring"
    NAME = "Add keys to keyring"
    WEB_ID, PAPER_ID = "C02", "C2.2"
    SKILLS = ("Grasping Thin or Small Objects", "Insertion and Alignment")
    SUCCESS_CRITERION = ("The robot movement stops after adding all loose keys to the keyring and placing the chained "
                         "keys onto the table. The robot should not remain in contact with the task objects.")
    AXES = ()
    KEYS = RING_KEYS
    STAGES = ("1 key on the ring", "2 keys on the ring", "3 keys on the ring", "4 keys on the ring",
              "the chained keys on the table", "the robot clear")

    # ── the split ring (``split_ring``) ──
    KEY_BRIDGE = {"key_1": 0.0030, "key_2": 0.0035, "key_3": 0.00205, "key_fob": 0.0032}   # m, hole to bow's end
    COIL_T = 0.0008              # m, the flat wire's thickness along the ring's axis (two coils: 1.6 mm high)
    COIL_RI, COIL_RO = 0.0105, 0.0130     # m, the coils' inner and outer radius (the kit's ID 21 / OD 26 mm)
    COIL_K = 1275.0              # N/m, the top coil's end against the bottom coil (Castigliano: docstring)
    COIL_DAMP = 5.0              # N s/m on the top coil's slide (twice critical: 2 sqrt(k m) = 2.4)
    COIL_MASS = 1.16e-3          # kg, one coil of steel: 0.8 x 2.5 mm x 74 mm at 7.85 g/cm3
    COIL_RANGE = 0.008           # m, the top coil's lift range
    COIL_SEG = 10.0              # deg, the coils' convex pieces
    CROSS_DEG = 8.0              # deg: the crossover climbs from the bottom coil to the top one from -8 to +8 deg
    MOUTH_DEG = 34.0             # deg: the top coil's free end stops this far short of the crossover (the fob's 6 mm
                                 # plate spans 29 deg of it: docstring)
    POCKET_DEG = 50.0            # deg: the bottom coil's end starts this far past it (the window:
                                 # docstring)
    END_A_DEG = 360.0 - CROSS_DEG - MOUTH_DEG     # the top coil's free end (where a key goes in)
    END_B_DEG = CROSS_DEG + POCKET_DEG            # the bottom coil's end (where the passage ends)
    ROOT_DEG = CROSS_DEG                          # the top coil's root on the crossover
    BEVEL = (0.0025, 0.0006)     # m: the top coil's free end, its underside bevelled 0.6 mm over the last 2.5 mm
    OPEN_DEG = 90.0              # deg: the top coil's last OPEN_DEG bent up, as a ring opener leaves a split ring,
    OPEN_GAP = 0.0048            # m: its free end's underside this far above the bottom coil at rest (bevel: 0.6 more);
                                 # the bend rises as a half cosine, level at both ends (docstring)
    BEND_SEG = 5.0               # deg, the bend's convex pieces
    STAY_DP, STAY_DEG = 0.001, 2.0    # a key held by the coils: it moves less than this over STILL_S

    # ── the ring's holder (``ring_holder``): the ring on its edge, its axis level and pointing at the robot
    # (the top coil toward it), held by contact alone: two sprung clips at its sides on the bottom coil's outer
    # edge and a back plate behind the bottom coil round the passage, on a post standing behind it ──
    HOLD_XY = (0.55, -0.10)      # m, the ring's centre over the table (robot base frame): beside the platform, clear
                                 # of the hand's body when it pinches at the platform's open edge
    HOLD_H = 0.150               # m, the ring's centre above the table (a hanging key's tip about 90 mm clear of it)
    HOLD_FACE = -65.0            # deg: the ring's axis toward the robot's side, -x turned this far about z (toward
                                 # the platform's side)
    HOLD_FACE_DEG = 30.0         # deg: the holder's heading, uniform within this of HOLD_FACE (docstring)
    HOLD_TILT = 45.0             # deg: the ring's axis tilted up this far (its face up toward the hand)
    HOLD_LOW = 0.0               # deg, the ring angle at its lowest point: in the window, where keys hang
    CLIP_ARCS = ((HOLD_LOW + 64.0, HOLD_LOW + 90.0), (HOLD_LOW + 90.0, HOLD_LOW + 116.0),
                 (HOLD_LOW + 244.0, HOLD_LOW + 278.0), (HOLD_LOW + 278.0, HOLD_LOW + 312.0))   # deg: the jaws' arcs,
                                 # end to end over each side, inside the passage, clear of the window and the top gap;
                                 # a jaw on the coil's outer edge and one on its inner edge at each (``jaw_list``)
    CLIP_PIECE = 4.0             # deg: each jaw's convex pieces at most this long along its arc
    CLIP_W = 0.0015              # m, a jaw's radial thickness
    CLIP_Z = (-0.0018, -0.0003)  # m along the ring's axis: the jaws stop 0.3 mm short of the coils' meeting face
    CLIP_REF = 24.0              # deg: a jaw this long has CLIP_K, CLIP_MASS and CLIP_DAMP, and each scales with its
                                 # arc (the same force per deg of arc, and the same sqrt(k / m))
    CLIP_K, CLIP_PRE = 10000.0, 0.0012   # N/m, m: each jaw on a radial slide, pressing the coil with 12 N per CLIP_REF
    CLIP_MASS, CLIP_DAMP = 0.10, 60.0    # kg, N s/m (about critical: 2 sqrt(k m) = 63; sqrt(k / m) dt = 0.63)
    CLIP_IN_FREE = 0.0006        # m: an inner jaw's travel out past the coil's inner edge (its slide's limit)
    CLIP_OUT_FREE = 0.0012       # m: an outer jaw's travel in past the coil's outer edge (its slide's limit; CLIP_PRE:
                                 # to its rest)
    BACK_R = (0.0095, 0.0140)    # m: the back plate's radii, behind the bottom coil from END_B_DEG round to
    BACK_SHORT = 18.0            # deg: this short of END_A_DEG (clear of keys hanging in the window)
    BACK_T = 0.0010              # m, its thickness
    BACK_GAP = 0.0003            # m: its face this far behind the bottom coil, which rests on pads standing that
    PAD_DEG, PAD_EVERY = 6.0, 45.0     # high off it: PAD_DEG wide, about every PAD_EVERY deg round the passage
    BAR_E = (-0.004, 0.0015)     # m along the ring's plane down from its centre: the bar from the back plate (behind
                                 # the centre, clear of ring_off's rear finger above and the hanging keys below)
    BAR_L = 0.030                # m: the bar runs this far back along the ring's axis to the post
    POST_BACK = 0.024            # m: the post's axis this far behind the ring's centre (level, away from the hand)
    POST_W, POST_D = 0.016, 0.010    # m: the post's width (level, along the ring's plane) and depth
    POST_TOP = 0.015             # m: the post's top this far below the ring's centre; it stands on the table
    TOP_GAP_DEG = 56.0           # deg: no back plate within this of the ring's top, where a hand's rear finger takes
                                 # the ring (the fingers reach 19.7 mm either side along the wire, 8 mm above the
                                 # centre)
    HOLD_FRICTION = "1.0 0.005 0.0001"   # rubber-faced

    # ── the keys' start: the kit platform (task 06's) on a plain box (``platform_riser``), so that the UMI can
    # pinch a key's overhang from the side, its closing axis vertical: the hand reaches 100.4 / 104.0 mm either
    # way along that axis (its collision geometry about the grasp point), and on the table the kit's sheet is
    # 53.7 mm up ──
    RISER_H = 0.120 - (PLATFORM_TOP + 0.030)    # m: the riser's height, the sheet's top 120 mm over the table (the
                                                # platform's body origin is 30 mm over its underside)
    RISER_HALF = 0.1295          # m, half the riser's square top: the platform's footprint
    PLAT_XY = (0.45, 0.30)       # m, the platform's centre (robot base frame)
    PLAT_YAW = math.pi           # its yaw: the open +y edge (the middle 194 mm, without the printed frame) toward the
                                 # robot's side (world -y), where the side pinch reaches (docstring)
    PLAT_OPEN_HALF = 0.097       # m, half the open stretch of that edge
    KEY_EXTENT = {"key_1": (0.0249, 0.0100), "key_2": (0.0251, 0.01153), "key_3": (0.0255, 0.0130),
                  "key_fob": (0.0192, 0.0155)}   # m: each key's half length (x) and half width (y), off its hulls
    PIECES = {                   # tok: (the kit's hulls cut, the most a piece spans along the cut axes (m), the axes)
        "fob": (("key_fob_c00", "key_fob_c01"), 0.0105, (0, 1)),       # its top plate (face down it lies on it)
    }

    KEY_YAW = 5.0 * DEG          # rad: each key's blade toward the open edge within this (task 06's OBJ_YAW)
    TIP_IN = (0.030, 0.070)      # m: each blade's tip starts this far in from the open edge, uniform
    LANE_GAP = 0.006             # m between the keys' footprints along the edge (each slides in its own lane)
    LANE_EDGE = 0.005            # m: the lanes stay this far inside the edge's open stretch
    REST_H = 0.030               # m, a part's origin at most this high over the table: resting on it
    AWAY_MIN = 0.050             # m, the grasp point from the ring's centre at the end (ContactBench's clear)
    HORIZON = 15240              # control steps (docstring)
    MULTI_CONTACT = False        # Genesis's multi-contact (docstring, "Conditioning")
    PRECISION = "64"             # Genesis's precision, fixed per process (docstring, "Conditioning")

    def __init__(self, *, robot, cameras, sim, render_mode: str | None = None, variant: str = "",
                 seed: int | None = None, **scene_kw):
        if getattr(gs, "np_float", None) is not np.float64:       # Genesis's precision is fixed when it starts
            raise RuntimeError(
                f"cb_{self.TASK} runs at Genesis precision '{self.PRECISION}' (float64) only, and this process runs "
                "Genesis at float32 (the precision is fixed per process): make it in a fresh process with "
                "sim=SimOptions(precision=\"64\") (dexsuite.options.SimOptions).")
        # PickPlaceTask's rigid options, with Genesis's multi-contact as MULTI_CONTACT (docstring, "Conditioning")
        scene_kw.setdefault("rigid_options", gs.options.RigidOptions(
            enable_joint_limit=True, use_gjk_collision=True, constraint_timeconst=2.0 * self.SIM_DT,
            batch_dofs_info=bool(self.BATCH_DOFS_INFO and int(sim.n_envs) > 1),
            noslip_iterations=int(self.NOSLIP_ITERATIONS), max_collision_pairs=self.MAX_COLLISION_PAIRS,
            multiplier_collision_broad_phase=self.BROAD_PHASE, box_box_detection=self.BOX_BOX_DETECTION,
            enable_multi_contact=self.MULTI_CONTACT))
        super().__init__(robot=robot, cameras=cameras, sim=sim, render_mode=render_mode, variant=variant, seed=seed,
                         **scene_kw)

    # ── the scene's assets and the wire's geometry ──

    @classmethod
    def _coil_piece(cls, a0: float, a1: float, zb: tuple, zt: tuple, n: int = 3) -> np.ndarray:
        """Corners of a piece of coil from a0 to a1 deg (ring frame), its underside and top running linearly from
        zb[0], zt[0] at a0 to zb[1], zt[1] at a1, at n stations along it (their hull follows the arcs within
        0.04 mm)."""
        pts = []
        for k in range(n):
            u = k / (n - 1)
            a = math.radians(a0 + u * (a1 - a0))
            z0, z1 = zb[0] + u * (zb[1] - zb[0]), zt[0] + u * (zt[1] - zt[0])
            for r in (cls.COIL_RI, cls.COIL_RO):
                pts += [(r * math.cos(a), r * math.sin(a), z0), (r * math.cos(a), r * math.sin(a), z1)]
        return np.array(pts)

    @classmethod
    def top_rise(cls, a: float) -> float:
        """The top coil's rise (m) at ring angle a (deg) off its rest on the bottom coil: none up to OPEN_DEG short of
        the free end, then the bend, a half cosine (level at both ends) up to OPEN_GAP at the free end."""
        u = min(1.0, max(0.0, (a - (cls.END_A_DEG - cls.OPEN_DEG)) / cls.OPEN_DEG))
        return cls.OPEN_GAP * 0.5 * (1.0 - math.cos(math.pi * u))

    @classmethod
    def coil_pieces(cls) -> dict[str, list[np.ndarray]]:
        """The split ring's convex pieces (ring frame, z = 0 where the coils meet; the top coil at rest): the bottom
        coil from its end round to the crossover and the crossover's climb (one fixed body), and the top coil from its
        root round to its bent-up, bevelled free end (the sprung body), the bend in pieces of at most BEND_SEG."""
        def run(a0, a1, z, n=None):
            n = n or max(1, round((a1 - a0) / cls.COIL_SEG))
            e = np.linspace(a0, a1, n + 1)
            return [cls._coil_piece(p, q, (z, z), (z + cls.COIL_T, z + cls.COIL_T))
                    for p, q in zip(e[:-1], e[1:], strict=True)]

        bottom = run(cls.END_B_DEG, 360.0 - cls.CROSS_DEG, -cls.COIL_T)
        e = np.linspace(-cls.CROSS_DEG, cls.CROSS_DEG, 5)

        def climb(a):
            return cls.COIL_T * ((a + cls.CROSS_DEG) / (2.0 * cls.CROSS_DEG) - 1.0)

        bottom += [cls._coil_piece(p, q, (climb(p), climb(q)), (climb(p) + cls.COIL_T, climb(q) + cls.COIL_T))
                   for p, q in zip(e[:-1], e[1:], strict=True)]
        bevel_deg = math.degrees(cls.BEVEL[0] / RING_R)
        bend0 = cls.END_A_DEG - max(cls.OPEN_DEG, bevel_deg)

        def under(a):
            return cls.top_rise(a) + cls.BEVEL[1] * max(0.0, 1.0 - (cls.END_A_DEG - a) / bevel_deg)

        top = run(cls.ROOT_DEG, bend0, 0.0)
        for a0, a1 in ((bend0, cls.END_A_DEG - bevel_deg), (cls.END_A_DEG - bevel_deg, cls.END_A_DEG)):
            if a1 - a0 > 1e-9:
                e = np.linspace(a0, a1, max(1, math.ceil((a1 - a0) / cls.BEND_SEG)) + 1)
                top += [cls._coil_piece(p, q, (under(p), under(q)),
                                        (cls.top_rise(p) + cls.COIL_T, cls.top_rise(q) + cls.COIL_T))
                        for p, q in zip(e[:-1], e[1:], strict=True)]
        return {"bottom": bottom, "top": top}

    @classmethod
    def split_ring(cls) -> cb.Variant:
        """The kit's keyring rebuilt as the real split ring it stands for (docstring): the bottom coil and
        the crossover as the ring's body on a free joint, and the top coil as a child
        body on a vertical slide at COIL_K, zero preload (rest on the bottom coil, the slide's lower limit) and
        COIL_DAMP.  Collision and visual geometry are the coils' convex pieces (``coil_pieces``), written as OBJ files
        next to the derived MJCF; the kit's mesh and hulls (the CAD's 2.5 x 2.5 mm band) are dropped."""
        out = _CACHE / "keyring_coils"

        def edit(root):
            out.mkdir(parents=True, exist_ok=True)
            asset, body = root.find("asset"), root.find("worldbody").find("body")
            tmpl = next(g for g in body.findall("geom") if g.get("mesh", "").startswith("c_"))
            keep = {k: tmpl.get(k) for k in ("friction", "solimp") if tmpl.get(k)}
            for el in list(body):
                body.remove(el)
            for m in list(asset.findall("mesh")):
                asset.remove(m)
            ET.SubElement(body, "freejoint", {"name": "keyring_free"})
            i_r = cls.COIL_MASS * (cls.COIL_RI ** 2 + cls.COIL_RO ** 2) / 2.0
            inertia = f"{0.51 * i_r:.4g} {0.51 * i_r:.4g} {i_r:.4g}"     # a flat ring, its thickness rounded up
            ET.SubElement(body, "inertial", {"pos": f"0 0 {-cls.COIL_T / 2}", "mass": f"{cls.COIL_MASS}",
                                             "diaginertia": inertia})
            top = ET.SubElement(body, "body", {"name": "keyring_top", "pos": "0 0 0"})
            ET.SubElement(top, "inertial", {"pos": f"0 0 {cls.COIL_T / 2}", "mass": f"{cls.COIL_MASS}",
                                            "diaginertia": inertia})
            ET.SubElement(top, "joint", {"name": "keyring_top_lift", "type": "slide", "axis": "0 0 1",
                                         "range": f"0 {cls.COIL_RANGE}", "stiffness": f"{cls.COIL_K}",
                                         "damping": f"{cls.COIL_DAMP}"})
            for name, parent in (("bottom", body), ("top", top)):
                for i, pts in enumerate(cls.coil_pieces()[name]):
                    f = out / f"{name}_{i:02d}.obj"
                    _write_hull(pts, f)
                    ET.SubElement(asset, "mesh", {"name": f"c_{name}_{i:02d}", "file": str(f)})
                    ET.SubElement(parent, "geom", {"name": f"keyring_{name}_c{i:02d}", "type": "mesh",
                                                   "mesh": f"c_{name}_{i:02d}", "group": "3", "rgba": "0.8 0.2 0.2 0",
                                                   **keep})
                    ET.SubElement(parent, "geom", {"name": f"keyring_{name}_v{i:02d}", "type": "mesh",
                                                   "mesh": f"c_{name}_{i:02d}", "contype": "0", "conaffinity": "0",
                                                   "group": "2", "rgba": "0.47 0.47 0.47 1"})

        return derived_variant("keyring", "coils", edit)

    @staticmethod
    def ring_angle(ring_p, ring_R, pts) -> torch.Tensor:
        """(B,) the angle (deg, 0-360) round the ring of points pts (B, 3), in the ring's frame."""
        loc = torch.einsum("bji,bj->bi", ring_R, pts - ring_p)
        return torch.rad2deg(torch.atan2(loc[:, 1], loc[:, 0])) % 360.0

    @classmethod
    def holder_R(cls, face: float = 0.0) -> np.ndarray:
        """World rotation of the held ring's frame: its axis toward the robot's side (-x turned HOLD_FACE deg plus
        `face` rad about z) tilted HOLD_TILT up, ring angle HOLD_LOW at its lowest point."""
        f, t = math.radians(cls.HOLD_FACE) + face, math.radians(cls.HOLD_TILT)
        n = np.array([-math.cos(f) * math.cos(t), -math.sin(f) * math.cos(t), math.sin(t)])
        e1 = np.array([0.0, 0.0, -1.0]) + n * math.sin(t)       # down, in the ring's plane
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        a = math.radians(cls.HOLD_LOW)
        return np.stack([math.cos(a) * e1 - math.sin(a) * e2, math.sin(a) * e1 + math.cos(a) * e2, n], axis=1)

    @staticmethod
    def _band_piece(a0: float, a1: float, r: tuple, z: tuple, n: int = 4) -> np.ndarray:
        """Corners of an annular piece from a0 to a1 deg, radii r, z (ring frame), at n stations along it."""
        pts = []
        for k in range(n):
            a = math.radians(a0 + (a1 - a0) * k / (n - 1))
            pts += [(rr * math.cos(a), rr * math.sin(a), zz) for rr in r for zz in z]
        return np.array(pts)

    @classmethod
    def back_pads(cls) -> list[float]:
        """The back plate's pads (ring angles, deg): each on the middle of the bottom coil's piece nearest a step of
        PAD_EVERY round the passage, so that each bears on one piece of the coil."""
        n = max(1, round((360.0 - cls.CROSS_DEG - cls.END_B_DEG) / cls.COIL_SEG))
        e = np.linspace(cls.END_B_DEG, 360.0 - cls.CROSS_DEG, n + 1)
        mids = 0.5 * (e[:-1] + e[1:])
        mids = mids[mids <= cls.END_A_DEG - cls.PAD_DEG / 2]
        out = []
        for t in np.arange(cls.END_B_DEG + cls.PAD_DEG, cls.END_A_DEG, cls.PAD_EVERY):
            c = float(mids[np.argmin(np.abs(mids - t))])
            if c not in out:
                out.append(c)
        return out

    @classmethod
    def _top_gap(cls, a0: float, a1: float) -> bool:
        """A piece of the back plate from a0 to a1 deg reaches within TOP_GAP_DEG of the ring's top."""
        top = cls.HOLD_LOW + 180.0
        return any(abs((a - top + 180.0) % 360.0 - 180.0) < cls.TOP_GAP_DEG for a in np.linspace(a0, a1, 7))

    @classmethod
    def holder_pieces(cls) -> dict[str, list[np.ndarray]]:
        """The holder's convex pieces in the held ring's frame: the back plate (pieces of at most 15 deg, BACK_GAP
        behind the bottom coil, none within TOP_GAP_DEG of the ring's top) and its pads (``back_pads``, up to the coil),
        the post and the bar behind the ring's centre that joins it to the back plate's two arcs (the fixed body), and
        each sprung jaw at its slide's rest, CLIP_PRE inside the coil's edge (one body per clip, ``jaw_list``)."""
        z_b = (-cls.COIL_T - cls.BACK_GAP - cls.BACK_T, -cls.COIL_T - cls.BACK_GAP)
        a1 = cls.END_A_DEG - cls.BACK_SHORT
        e = np.linspace(cls.END_B_DEG, a1, math.ceil((a1 - cls.END_B_DEG) / 15.0) + 1)
        base = [cls._band_piece(p, q, cls.BACK_R, z_b) for p, q in zip(e[:-1], e[1:], strict=True)
                if not cls._top_gap(p, q)]
        z_p = (-cls.COIL_T - cls.BACK_GAP, -cls.COIL_T)
        base += [cls._band_piece(c - cls.PAD_DEG / 2, c + cls.PAD_DEG / 2, cls.BACK_R, z_p, 3)
                 for c in cls.back_pads() if not cls._top_gap(c - cls.PAD_DEG / 2, c + cls.PAD_DEG / 2)]
        a, t = math.radians(cls.HOLD_LOW), math.radians(cls.HOLD_TILT)
        down, side = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        plumb = math.cos(t) * down - math.sin(t) * ez            # the world's down, in the ring's frame
        back = -(math.sin(t) * down + math.cos(t) * ez)          # level, away from the hand

        def box(u, a_, v, b_, w, c_):
            return np.array([aa * u + bb * v + cc * w for aa in a_ for bb in b_ for cc in c_])

        base.append(box(down, cls.BAR_E, side, (-cls.BACK_R[1], cls.BACK_R[1]), ez, (-cls.BAR_L, z_b[0])))
        base.append(box(back, (cls.POST_BACK - cls.POST_D / 2, cls.POST_BACK + cls.POST_D / 2), side,
                        (-cls.POST_W / 2, cls.POST_W / 2), plumb, (cls.POST_TOP, cls.HOLD_H - 0.0005)))
        jaws = []
        for c, a0, a1, inner in cls.jaw_list():
            out = np.array([math.cos(math.radians(c)), math.sin(math.radians(c)), 0.0])
            r = (cls.COIL_RI - cls.CLIP_W, cls.COIL_RI) if inner else (cls.COIL_RO, cls.COIL_RO + cls.CLIP_W)
            e = np.linspace(a0, a1, math.ceil((a1 - a0) / cls.CLIP_PIECE - 1e-9) + 1)
            jaws.append([cls._band_piece(p, q, r, cls.CLIP_Z, 2) + (1.0 if inner else -1.0) * cls.CLIP_PRE * out
                         for p, q in zip(e[:-1], e[1:], strict=True)])
        return {"base": base, "jaws": jaws}

    @classmethod
    def jaw_list(cls) -> list[tuple[float, float, float, bool]]:
        """The jaws: (centre, start, end deg, on the inner edge) per jaw, the outer ones first (one per arc of
        CLIP_ARCS on the coil's outer edge, then one per arc on its inner edge)."""
        out = [(0.5 * (a0 + a1), a0, a1, False) for a0, a1 in cls.CLIP_ARCS]
        return out + [(c, a0, a1, True) for c, a0, a1, _ in out]

    @classmethod
    def ring_holder(cls) -> cb.Variant:
        """The ring's holder (docstring), written next to a derived copy of the kit's keyring MJCF with all of the
        keyring dropped: one fixed body (no free joint) in the held ring's frame with the back plate, the post and the
        bar, and a child body per clip on a slide along its radius, inward for a jaw on the coil's outer edge and
        outward for one on its inner edge (CLIP_K, CLIP_MASS and CLIP_DAMP scaled with the jaw's arc over CLIP_REF;
        at rest CLIP_PRE inside the coil's edge, so that seated it presses the coil with CLIP_PRE times its
        stiffness; it travels 1 mm back from there and CLIP_IN_FREE or CLIP_OUT_FREE on past the edge).  Collision
        and visual geometry are the convex pieces of ``holder_pieces``, rubber-faced (HOLD_FRICTION)."""
        out = _CACHE / "keyring_holder_pieces"

        def edit(root):
            out.mkdir(parents=True, exist_ok=True)
            asset, body = root.find("asset"), root.find("worldbody").find("body")
            body.set("name", "keyring_holder")
            for el in list(body):
                body.remove(el)
            for m in list(asset.findall("mesh")):
                asset.remove(m)
            pieces = cls.holder_pieces()

            def geoms(parent, name, pts_list):
                for i, pts in enumerate(pts_list):
                    f = out / f"{name}_{i:02d}.obj"
                    _write_hull(pts, f)
                    ET.SubElement(asset, "mesh", {"name": f"h_{name}_{i:02d}", "file": str(f)})
                    ET.SubElement(parent, "geom", {"name": f"holder_{name}_c{i:02d}", "type": "mesh",
                                                   "mesh": f"h_{name}_{i:02d}", "group": "3", "rgba": "0.8 0.2 0.2 0",
                                                   "friction": cls.HOLD_FRICTION})
                    ET.SubElement(parent, "geom", {"name": f"holder_{name}_v{i:02d}", "type": "mesh",
                                                   "mesh": f"h_{name}_{i:02d}", "contype": "0", "conaffinity": "0",
                                                   "group": "2", "rgba": "0.12 0.12 0.12 1"})

            ET.SubElement(body, "inertial", {"pos": "0 0 0", "mass": "0.2", "diaginertia": "1e-4 1e-4 1e-4"})
            geoms(body, "base", pieces["base"])
            for k, ((c, a0, a1, inner), pts) in enumerate(zip(cls.jaw_list(), pieces["jaws"], strict=True)):
                a, sc, sg = math.radians(c), (a1 - a0) / cls.CLIP_REF, 1.0 if inner else -1.0
                hi = -cls.CLIP_PRE + (cls.CLIP_IN_FREE if inner else cls.CLIP_OUT_FREE)
                jaw = ET.SubElement(body, "body", {"name": f"keyring_holder_jaw{k}", "pos": "0 0 0"})
                ET.SubElement(jaw, "inertial", {"pos": " ".join(f"{v:.5f}" for v in np.vstack(pts).mean(axis=0)),
                                                "mass": f"{cls.CLIP_MASS * sc:.5f}", "diaginertia": "1e-7 1e-7 1e-7"})
                ET.SubElement(jaw, "joint", {"name": f"keyring_holder_clip{k}", "type": "slide",
                                             "axis": f"{sg * math.cos(a):.6f} {sg * math.sin(a):.6f} 0",
                                             "range": f"{-cls.CLIP_PRE - 0.001} {hi}",
                                             "stiffness": f"{cls.CLIP_K * sc:.3f}",
                                             "damping": f"{cls.CLIP_DAMP * sc:.3f}"})
                geoms(jaw, f"jaw{k}", pts)

        return derived_variant("keyring", "holder", edit)

    @staticmethod
    def _wire_points(ring_p, ring_R, top_p, top_R, angles, frame: str, z) -> torch.Tensor:
        """(B, n, 3) points on a coil's centre-line at ring angles (deg) and heights z (m, per angle) in the ring's
        frame ('ring') or the top coil's ('top')."""
        a = torch.deg2rad(torch.as_tensor(angles, dtype=ring_p.dtype, device=ring_p.device))
        zz = torch.as_tensor(z, dtype=ring_p.dtype, device=ring_p.device).expand_as(a)
        loc = torch.stack([RING_R * torch.cos(a), RING_R * torch.sin(a), zz], dim=-1)
        p, R = (ring_p, ring_R) if frame == "ring" else (top_p, top_R)
        return p[:, None, :] + torch.einsum("bij,nj->bni", R, loc)

    @classmethod
    def wire_loops(cls, ring_p, ring_R, top_p, top_R, step: float = 3.0) -> tuple[torch.Tensor, torch.Tensor]:
        """The split ring's two closed loops (B, n, 3), MEASURED (the ring's pose and the top coil's, each at its
        centre-line): the bottom loop runs the bottom coil from its end round the passage to the free end's angle and
        the top one the top coil over the same arc; both then go on along the one strand of the window (the bottom
        coil in the mouth, the crossover, the top coil in the pocket past the bottom coil's end) and close across the
        coils at the passage's ends.  A key whose hole links both loops hangs on the whole wire (both coils, or the one
        strand of the window); a key in the passage, its bridge between the coils, links the top loop only."""
        arc = np.arange(cls.END_B_DEG, cls.END_A_DEG + 1e-6, step)
        mouth = np.arange(cls.END_A_DEG, 360.0 - cls.CROSS_DEG + 1e-6, step / 2)
        cross = np.linspace(-cls.CROSS_DEG, cls.CROSS_DEG, 9)
        pocket = np.arange(cls.CROSS_DEG, cls.END_B_DEG + 1e-6, step)
        h = cls.COIL_T / 2
        window = torch.cat([
            cls._wire_points(ring_p, ring_R, top_p, top_R, mouth, "ring", -h),
            cls._wire_points(ring_p, ring_R, top_p, top_R, cross, "ring",
                             torch.as_tensor(cls.COIL_T * ((cross + cls.CROSS_DEG) / (2 * cls.CROSS_DEG) - 1.0) + h)),
            cls._wire_points(ring_p, ring_R, top_p, top_R, pocket, "top", h)], dim=1)
        bottom = cls._wire_points(ring_p, ring_R, top_p, top_R, arc, "ring", -h)
        rise = torch.as_tensor([h + cls.top_rise(a) for a in arc])
        top = cls._wire_points(ring_p, ring_R, top_p, top_R, arc, "top", rise)
        return torch.cat([bottom, window], dim=1), torch.cat([top, window], dim=1)

    @staticmethod
    def loop_linking(loop: torch.Tensor, key_p, key_R, asset: str) -> torch.Tensor:
        """(B,) the linking number of a closed polyline (B, n, 3) with a key's ring hole (``linking_number``'s count of
        the loop's signed crossings of the key's mid-plane inside the hole)."""
        x0, x1, y0, y1 = KEY_HOLE[asset]
        loc = torch.einsum("bji,bnj->bni", key_R, loop - key_p[:, None, :])
        nxt = torch.roll(loc, -1, dims=1)
        z0, z1 = loc[..., 2], nxt[..., 2]
        t = (z0 / (z0 - z1).where((z0 - z1).abs() > 1e-12, torch.full_like(z0, 1e-12))).clamp(0.0, 1.0)
        pt = loc + t[..., None] * (nxt - loc)
        hit = ((z0 < 0) != (z1 < 0)) & (pt[..., 0] > x0) & (pt[..., 0] < x1) & (pt[..., 1] > y0) & (pt[..., 1] < y1)
        return (hit.long() * torch.sign(z1 - z0).long()).sum(dim=1)

    @classmethod
    def platform_riser(cls) -> cb.Variant:
        """A plain box under the kit platform (docstring): the platform's footprint, RISER_H tall, its
        origin at its centre (a derived copy of the kit's platform MJCF with all of the platform dropped)."""

        def edit(root):
            asset, body = root.find("asset"), root.find("worldbody").find("body")
            body.set("name", "platform_riser")
            for el in list(body):
                body.remove(el)
            for m in list(asset.findall("mesh")):
                asset.remove(m)
            size = f"{cls.RISER_HALF} {cls.RISER_HALF} {cls.RISER_H / 2}"
            ET.SubElement(body, "inertial", {"pos": "0 0 0", "mass": "2.0", "diaginertia": "0.01 0.01 0.01"})
            ET.SubElement(body, "geom", {"name": "riser_c", "type": "box", "size": size, "group": "3",
                                         "rgba": "0.8 0.2 0.2 0", "friction": "0.5 0.005 0.0001"})
            ET.SubElement(body, "geom", {"name": "riser_v", "type": "box", "size": size, "contype": "0",
                                         "conaffinity": "0", "group": "2", "rgba": "0.55 0.55 0.55 1"})

        return derived_variant("platform", "riser", edit)

    @staticmethod
    def _slab(hull, i: int, a: float, b: float):
        """The convex mesh ``hull`` cut to a <= x_i <= b (a convex piece): the hull of its vertices in the slab and its
        edges' crossings of the two planes."""
        import trimesh

        V, E = hull.vertices, hull.edges_unique
        pts = [V[(V[:, i] >= a - 1e-12) & (V[:, i] <= b + 1e-12)]]
        u, w = V[E[:, 0]], V[E[:, 1]]
        for c in (a, b):
            m = (u[:, i] - c) * (w[:, i] - c) < 0
            t = (c - u[m, i]) / (w[m, i] - u[m, i])
            pts.append(u[m] + (w[m] - u[m]) * t[:, None])
        return trimesh.convex.convex_hull(np.concatenate(pts))

    @classmethod
    def key_pieces(cls, tok: str) -> cb.Variant:
        """The kit's key ``tok`` with the convex hulls PIECES names cut by planes square to the PIECES axes (its frame)
        into equal pieces at most the PIECES span along them (docstring, "Conditioning"): the same solid and
        volume, the inertia the kit's (its MJCF gives it); a piece is as wide and thick as its hull where it is cut."""
        import trimesh

        names, span, axes = cls.PIECES[tok]
        src = Path(cb.variant(KEY_ASSETS[tok]).file()).resolve()

        def edit(root):
            meshdir = Path(root.find("compiler").get("meshdir"))
            asset, body = root.find("asset"), root.find("worldbody").find("body")
            files = {m.get("name"): m.get("file") for m in asset.findall("mesh")}
            out = _CACHE / f"{src.parent.name}_pieces"
            out.mkdir(parents=True, exist_ok=True)
            for g in [g for g in body.findall("geom") if g.get("name") in names]:
                hull = trimesh.load(meshdir / files[g.get("mesh")], force="mesh")
                lo, hi = hull.bounds
                pieces = [hull]
                for i in axes:
                    n = max(1, math.ceil((hi[i] - lo[i]) / span))
                    cuts = [lo[i] + (hi[i] - lo[i]) * k / n for k in range(n + 1)]
                    pieces = [cls._slab(pc, i, cuts[k], cuts[k + 1]) for pc in pieces for k in range(n)]
                at = list(body).index(g)
                body.remove(g)
                for k, pc in enumerate(pieces):
                    name = f"{g.get('mesh')}_{k}"
                    f = out / f"{name}.obj"
                    tmp = out / f"{name}.{os.getpid()}.tmp.obj"
                    pc.convex_hull.export(tmp)
                    os.replace(tmp, f)
                    ET.SubElement(asset, "mesh", {"name": name, "file": str(f)})
                    body.insert(at + k, ET.Element("geom", {**g.attrib, "name": f"{g.get('name')}_{k}", "mesh": name}))

        return derived_variant(KEY_ASSETS[tok], "pieces", edit)

    def _build_scene(self) -> None:
        (px, py), (hx, hy) = self.PLAT_XY, self.HOLD_XY
        self.riser = self.add_part(self.platform_riser(), pos=(px, py, TABLE_Z + self.RISER_H / 2), fixed=True)
        self.platform = self.add_part(cb.variant("platform"), pos=(px, py, TABLE_Z + self.RISER_H + 0.03), fixed=True)
        self.holder = self.add_part(self.ring_holder(), pos=(hx, hy, TABLE_Z + self.HOLD_H), fixed=True)
        self.ring = self.add_part(self.split_ring(), pos=(0.2, -0.5, 0.02), fixed=False)
        self.keys = {t: self.add_part(self.key_pieces(t) if t in self.PIECES else cb.variant(KEY_ASSETS[t]),
                                      pos=(0.25 + 0.06 * i, -0.5, 0.01), fixed=False)
                     for i, t in enumerate(self.KEYS)}

    def _reset_task(self, envs_idx) -> None:
        r = self._rng
        self.place(self.riser, self.PLAT_XY, self.PLAT_YAW, envs_idx=envs_idx)
        self.place(self.platform, self.PLAT_XY, self.PLAT_YAW, z=TABLE_Z + self.RISER_H - self.platform.z_lo,
                   envs_idx=envs_idx)
        top = TABLE_Z + self.RISER_H - self.platform.z_lo + PLATFORM_TOP
        c, s_ = math.cos(self.PLAT_YAW), math.sin(self.PLAT_YAW)
        # the keys' lanes along the open edge in a random order, the slack shared out at random between them and
        # the stretch's ends (uniform spacings: every layout that fits is as likely, and one always fits)
        names = list(self.keys)
        yaw = {nm: r.uniform(-self.KEY_YAW, self.KEY_YAW) for nm in names}
        ext = {nm: self.KEY_EXTENT[KEY_ASSETS[nm]] for nm in names}
        w = {nm: ext[nm][1] * math.cos(yaw[nm]) + ext[nm][0] * abs(math.sin(yaw[nm]))
             for nm in names}                                    # each footprint's half width along the edge
        span = 2.0 * (self.PLAT_OPEN_HALF - self.LANE_EDGE)
        slack = span - sum(2.0 * v for v in w.values()) - self.LANE_GAP * (len(names) - 1)
        assert slack > 0.0, "cb_add_keys_to_keyring: the keys do not fit along the open edge"
        cuts = np.sort(np.array([r.uniform(0.0, slack) for _ in names]))
        gaps = np.diff(np.concatenate([[0.0], cuts]))
        poses, at = {}, -0.5 * span
        for k, i in enumerate(r.permutation(len(names))):
            nm = names[int(i)]
            half_l = self.KEY_EXTENT[KEY_ASSETS[nm]][0]
            at += gaps[k] + w[nm]
            v = PLATFORM_HALF - r.uniform(*self.TIP_IN) - half_l * math.cos(yaw[nm])
            poses[nm] = (at, v, self.PLAT_YAW + math.pi / 2 + yaw[nm])
            at += w[nm] + self.LANE_GAP
        for nm, part in self.keys.items():
            u, v, yaw = poses[nm]
            qk = yaw_quat(yaw)
            if r.random() < 0.5:
                qk = _qmul(qk, (0.0, 1.0, 0.0, 0.0))        # face down: turned over about its x axis
            xy = (self.PLAT_XY[0] + c * u - s_ * v, self.PLAT_XY[1] + s_ * u + c * v)
            self.place_free(part, xy, 0.0, top + KEY_HALF_T[KEY_ASSETS[nm]] + 0.0001, quat=qk, envs_idx=envs_idx)
        # the holder's heading, drawn after the keys' layout: each seed's layout is the one measured at rest
        z = TABLE_Z + self.HOLD_H
        q = R_to_quat(self.holder_R(math.radians(r.uniform(-self.HOLD_FACE_DEG, self.HOLD_FACE_DEG))))
        self.place_free(self.holder, self.HOLD_XY, 0.0, z, quat=q, envs_idx=envs_idx)
        for k in range(len(self.jaw_list())):
            self.set_joint_q(self.holder, f"keyring_holder_clip{k}", -self.CLIP_PRE, envs_idx=envs_idx)
        self.place_free(self.ring, self.HOLD_XY, 0.0, z, quat=q, envs_idx=envs_idx)
        self.set_joint_q(self.ring, "keyring_top_lift", 0.0, envs_idx=envs_idx)

    def sheet_frame(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3) centre of the platform sheet's top face and (B, 3, 3) the platform's rotation (its +y: the open
        edge's outward normal)."""
        p, R = self.part_pose(self.platform)
        return p + R[:, :, 2] * PLATFORM_TOP, R

    # ── the ring's state ──
    def lift(self) -> torch.Tensor:
        """(B,) the top coil's lift off the bottom coil (m)."""
        return self.joint_q(self.ring, "keyring_top_lift")

    def top_frame(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3) the top coil body's origin (on its underside's plane) and (B, 3, 3) its rotation (measured)."""
        link = self.ring.entity.get_link("keyring_top")
        return (link.get_pos().reshape(self._B, 3).to(self.device),
                quat_to_R(link.get_quat().reshape(self._B, 4).to(self.device)))

    def loops(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.wire_loops(*self.part_pose(self.ring), *self.top_frame())

    def links(self, tok: str) -> tuple[torch.Tensor, torch.Tensor]:
        """(B,), (B,) key `tok`'s linking numbers with the bottom loop and the top loop (``wire_loops``)."""
        kp, kR = self.part_pose(self.keys[tok])
        lb, lt = self.loops()
        a = KEY_ASSETS[tok]
        return self.loop_linking(lb, kp, kR, a), self.loop_linking(lt, kp, kR, a)

    def depth(self, tok: str) -> torch.Tensor:
        """(B,) how far key `tok`'s bridge (its middle) is round the ring from the top coil's free end, the way the
        passage runs (deg)."""
        a = KEY_ASSETS[tok]
        kp, kR = self.part_pose(self.keys[tok])
        b = kp + kR[:, :, 0] * (KEY_HOLE[a][0] - 0.5 * self.KEY_BRIDGE[a])
        return (self.END_A_DEG - self.ring_angle(*self.part_pose(self.ring), b)) % 360.0

    def on_ring(self, tok: str) -> torch.Tensor:
        """(B,) key `tok` hangs on the ring's whole wire: its hole links both loops."""
        lb, lt = self.links(tok)
        return (lb.abs() == 1) & (lt.abs() == 1)

    def n_on(self) -> torch.Tensor:
        return torch.stack([self.on_ring(t) for t in self.keys], dim=1).sum(dim=1)

    def off_holder(self) -> torch.Tensor:
        """(B,) the ring and the keys touch nothing of the holder."""
        return sum(self.contact(self.holder, p) for p in self.task_parts()) <= CONTACT_FREE_N

    def resting(self) -> torch.Tensor:
        """(B,) the ring and every key low on the table (origin at most REST_H up) and still for STILL_S (moved
        less than STAY_DP and STAY_DEG, the robot off them)."""
        low = torch.stack([self.part_pose(p)[0][:, 2] <= TABLE_Z + self.REST_H for p in self.task_parts()], dim=1)
        still = (self.episode_time()[:, None] - self._anchor_t) >= STILL_S
        return (low & still).all(dim=1)

    def chain_on_table(self) -> torch.Tensor:
        return (self.n_on() == len(self.keys)) & self.off_holder() & self.resting()

    # ── tracking and checks ──
    def _after_build(self) -> None:
        super()._after_build()
        n, dev = len(self.task_parts()), self.device
        self._anchor_p = torch.full((self._B, n, 3), 1e3, device=dev)
        self._anchor_R = torch.eye(3, device=dev).repeat(self._B, n, 1, 1)
        self._anchor_t = torch.zeros(self._B, n, device=dev)

    def _reset_tracking(self, envs_idx) -> None:
        super()._reset_tracking(envs_idx)
        if hasattr(self, "_anchor_t"):
            idx = slice(None) if envs_idx is None else envs_idx
            self._anchor_p[idx] = 1e3
            self._anchor_t[idx] = 0.0

    def _task_obs(self) -> dict[str, torch.Tensor]:
        return {**super()._task_obs(), "ring_lift": self.lift().reshape(self._B, 1)}

    def _make_obs(self) -> dict:
        """Every task's observation, its float64 leaves in float32 as the spaces declare (the physics runs at
        PRECISION)."""
        def f32(v):
            if isinstance(v, dict):
                return {k: f32(x) for k, x in v.items()}
            if torch.is_tensor(v) and v.dtype == torch.float64:
                return v.float()
            if isinstance(v, np.ndarray) and v.dtype == np.float64:
                return v.astype(np.float32)
            return v

        return f32(super()._make_obs())

    def _released(self) -> torch.Tensor:
        away = (self.grasp_point().to(self.device) - self.part_pose(self.ring)[0]).norm(dim=-1) > self.AWAY_MIN
        return (self.released_for() >= STILL_S) & away

    def _sample(self) -> None:
        now = self.episode_time()
        touch = self.robot_on(self.task_parts()) > CONTACT_FREE_N
        cos_tol = math.cos(math.radians(self.STAY_DEG))
        for i, part in enumerate(self.task_parts()):
            p, R = self.part_pose(part)
            turn = ((self._anchor_R[:, i].transpose(1, 2) @ R).diagonal(dim1=1, dim2=2).sum(dim=1) - 1.0) / 2.0
            moved = ((p - self._anchor_p[:, i]).norm(dim=-1) > self.STAY_DP) | (turn < cos_tol) | touch
            self._anchor_p[:, i] = torch.where(moved[:, None], p, self._anchor_p[:, i])
            self._anchor_R[:, i] = torch.where(moved[:, None, None], R, self._anchor_R[:, i])
            self._anchor_t[:, i] = torch.where(moved, now, self._anchor_t[:, i])
        n = self.n_on()
        for k in range(1, len(self.keys) + 1):
            self.reach_stage(k, n >= k)
        chained = self.chain_on_table()
        self.reach_stage(len(self.keys) + 1, chained)
        self.reach_stage(len(self.keys) + 2, chained & self._released())

    def _criteria(self) -> dict[str, torch.Tensor]:
        return {
            "all_keys_on_ring": self.n_on() == len(self.keys),
            "ring_out_of_holder": self.off_holder(),
            "chain_resting_on_table": self.resting(),
            "released_and_clear": self._released(),
            "robot_stopped": self.robot_stopped(),
        }
