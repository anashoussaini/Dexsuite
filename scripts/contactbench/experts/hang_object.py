"""Scripted expert for ``cb_hang_object`` (ContactBench's task 9 expert, on DexSuite's Franka + UMI).

The object starts pinched between the pads (the paper's "in hand").  A plate (the wrench, the ruler) is threaded
by its hole onto the hook nearest the robot's centre line, closed-loop on the MEASURED hole the way ContactBench's
``appendix_tasks/_hang_plate.py`` threads it, and let go on the stub:

  0  squeeze (SQUEEZE_N per finger) and read the grasp: the plate's pose relative to the hand;
  1  turn the plate about the vertical approach (the wrist's last joint) until its length lies in the hook's
     vertical plane, then carry it to a hover HOVER_U out along the hook's 60 deg stub, tilted 30 deg (its hole's
     axis along the stub);
  2  thread straight down the stub until the hole is THREAD_U past the cap's centre;
  3  open the pads: the plate slides down the stub, round the bend and onto the bar under its own weight;
  4  back the hand off along the plate's normal and up, hold still.

Step 2 follows the stub's axis with the HOLE, not the hand: a rate-limited integral on (commanded - measured) hole
centre shifts the grasp target, which absorbs the arm's tracking error and any slip in the pinch; the thread slows
while the hole is off the axis (GATE_E) or the wrist force departs from the free plate's (GATE_F, ContactBench's
force gate).  ContactBench carries the plate round the bend and onto the bar before letting go (a thick plate let go
on its stub wedged there in its simulation); on the Franka that needs the hand horizontal 0.10 m above the table,
outside the arm's joint limits (the forearm points down at the hook's height and joint 6 cannot bend the hand up
to horizontal; the IK drives joint 5 onto its stop).  Let go on the stub here, the plate slides onto the bar (from
the cap's centre to 4 mm past it, both plates: hung within 0.5 s).

The keychain hangs by its ring, carried upright with the hand pointing down (the ring's normal along the hook):

  0  squeeze the band lightly (RING_SQUEEZE_N); turn about the approach until the ring faces along the hook;
  1  carry the ring to a hover 60 mm out from the wall, then down to the pass height; let the keys settle;
  2  slide the ring along the hook (RING_PATH) until its plane is over the bar: the hook's tip and stub pass
     through the ring above the keys' bows, a corridor 2.9 mm high where the ring's inside passes the cap's top
     while the bows hang under the bend (the bows' rounded rims measured off key 1's mesh, the keys free to shift
     2 mm in their slots; the fingers pinch the band at the ring's side, clear of the hook), closed-loop on the
     MEASURED ring centre;
  3  open the pads RING_OPEN: the ring drops 7 mm onto the bar 18 mm from the wall; back the hand up and off,
     hold still.

    python scripts/contactbench/experts/hang_object.py [wrench|ruler|keychain] [--seed N] [--episodes N]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.contactbench.experts._common import Pilot, mat_to_quat, np1, quat_to_mat, smooth  # noqa: E402
from scripts.contactbench.experts._pick_place import move_gap, run_cli, still  # noqa: E402

SQUEEZE_N = 4.0              # N per finger (ContactBench's wrench pinch: ~5.6 N per pad)
HOVER_U = -0.035             # m, hover 35 mm out along the hook's stub axis (ContactBench)
THREAD_U = 0.004             # m, threaded: 4 mm past the cap's centre (ContactBench)
TILT = math.radians(30.0)    # the plate's tilt from horizontal on the stub: its hole's axis along the stub
V_PATH = 0.012               # m/s down the stub (ContactBench)
A_PATH = 0.030               # m/s^2
GATE_E = (0.0003, 0.0008)    # m: the thread slows to CREEP between these hole errors across the axis ...
GATE_F = (0.5, 2.0)          # N: ... and these changes of the wrist force (ContactBench gates on the plate-board
CREEP = 0.1                  #    force, 0.6-2.5 N); the integral is frozen above GATE_F[1]
TURN_S = 2.0                 # s, the turn about the approach
CARRY_S = 3.0                # s, from there to the hover
CORR_K, CORR_STEP, CORR_MAX = 0.15, 0.0006, 0.010   # hole loop: gain per step, rate limit (m/step), authority (m)
CORR_DB, CORR_ALPHA = 0.00015, 0.5                  # deadband (m), error filter
OPEN_EXTRA = 0.006           # m of clearance per pad when open
RETREAT_N, RETREAT_UP = 0.050, 0.040   # m
RING_SQUEEZE_N = 1.5         # N per finger on the 2.5 mm band (the keychain weighs 31 mN)
# the ring centre's path (board frame x along the hook from the wall, z; m): a hover 30 mm up, down, along the hook
# over the cap (the ring's inside clears the cap's top above 67.4 mm, the keys' bows clear the bend's underside
# below 69.3-70.3 mm), down past the stub, over the bar (the bows under it below 68.8 mm), where it is let go
RING_PATH = ((0.060, 0.0986), (0.060, 0.0686), (0.029, 0.0686), (0.025, 0.0660), (0.018, 0.0640))
RING_OPEN = 0.003            # m per pad: the open wall-side finger stays 10 mm above the wall's top
V_RING = 0.006               # m/s along the hook
SETTLE_S = 1.5               # s at the hover for the keys to stop swinging


def hook_world(env, k: int, x: float, z: float) -> np.ndarray:
    """A point of hook k's x-z section (board frame) in the world."""
    from dexsuite.environments.single.contactbench.pick_place import HOOK_YS

    pb, Rb = (np1(t) for t in env.board_frame())
    return pb.reshape(3) + Rb.reshape(3, 3) @ np.array([x, HOOK_YS[k], z])


def pick_hook(env) -> int:
    """The hook nearest the robot's centre line (y = 0)."""
    from dexsuite.environments.single.contactbench.pick_place import HOOK_CAP_C, HOOK_YS

    ys = [abs(hook_world(env, k, *HOOK_CAP_C)[1]) for k in range(len(HOOK_YS))]
    return int(np.argmin(ys))


class HoleGuide:
    """Hook k's stub axis as a path for the hole, and the grasp target that puts the MEASURED hole on a commanded
    point (ContactBench's ``HookPath`` and ``HangExpert``)."""

    def __init__(self, env, pilot: Pilot, k: int, d_sign: float, hole_b):
        self.env, self.pilot, self.k, self.d_sign = env, pilot, k, d_sign
        _, Rb = (np1(t) for t in env.board_frame())
        self.ex = Rb.reshape(3, 3)[:, 0]                 # along the hook, out of the wall (toward the robot)
        self.ez = np.array([0.0, 0.0, 1.0])
        self.corr = np.zeros(3)
        self.ef = np.zeros(3)
        self.f0 = pilot.hand_force()                     # the wrist force with the plate free (its weight)
        p, R = self.plate_pose()
        gp = np1(env.grasp_point()).reshape(3)
        Rw = quat_to_mat(pilot._wrist()[1])
        self.gp_o = R.T @ (gp - p)                       # the grasp point in the plate's frame
        self.R_rel = R.T @ Rw                            # the wrist in the plate's frame
        self.hole_b = np.asarray(hole_b, float)

    def plate_pose(self):
        p, R = (np1(t) for t in self.env.part_pose(self.env.obj))
        return p.reshape(3), R.reshape(3, 3)

    def hole_now(self) -> np.ndarray:
        return np1(self.env.hole()[0]).reshape(3)

    def point(self, u: float) -> np.ndarray:
        """The hole's commanded centre: u along the stub's axis from the cap's centre (u < 0: beyond the tip)."""
        from dexsuite.environments.single.contactbench.pick_place import hook_xz

        return hook_world(self.env, self.k, *hook_xz(u))

    def across(self, u: float) -> float:
        """The MEASURED hole's distance from its commanded point at u, across the axis (m)."""
        t = self.point(u + 1e-4) - self.point(u - 1e-4)
        t = t / np.linalg.norm(t)
        e = self.point(u) - self.hole_now()
        return float(np.linalg.norm(e - t * float(e @ t)))

    def plate_R(self, tilt: float) -> np.ndarray:
        """The plate's rotation at a tilt: its normal toward the robot and up, hole -> centre of mass down it."""
        n = math.sin(tilt) * self.ex + math.cos(tilt) * self.ez
        d = math.cos(tilt) * self.ex - math.sin(tilt) * self.ez
        x = self.d_sign * d
        return np.column_stack([x, np.cross(n, x), n])

    def target(self, H, R):
        """The grasp target and wrist quaternion that put the hole at H with the plate at R (plus the loop's
        correction)."""
        p = np.asarray(H, float) - R @ self.hole_b
        return p + R @ self.gp_o + self.corr, mat_to_quat(R @ self.R_rel)

    def correct(self, H_cmd) -> None:
        """One step of the hole loop: integrate the filtered, dead-banded hole error into the correction."""
        e = np.asarray(H_cmd, float) - self.hole_now()
        self.ef = self.ef + CORR_ALPHA * (e - self.ef)
        ee = np.sign(self.ef) * np.maximum(np.abs(self.ef) - CORR_DB, 0.0)
        self.corr = np.clip(self.corr + np.clip(CORR_K * ee, -CORR_STEP, CORR_STEP), -CORR_MAX, CORR_MAX)


def _ramp(x: float, lo: float, hi: float) -> float:
    """1 below lo, 0 above hi, linear between."""
    return min(1.0, max(0.0, (hi - x) / (hi - lo)))


def follow(guide: HoleGuide, pilot: Pilot, u0: float, u1: float, R, gap: float):
    """Drive the hole along the stub's axis from u0 to u1 (accel-limited, V_PATH) with the plate at R, closed-loop
    on the MEASURED hole and gated on its error across the axis and on the wrist force."""
    dt = pilot.env.control_dt
    u, v = u0, 0.0
    for _ in range(int(40.0 / dt)):
        rem = u1 - u
        if rem <= 1e-6:
            break
        df = float(np.linalg.norm(pilot.hand_force() - guide.f0))
        gate = max(CREEP, min(_ramp(guide.across(u), *GATE_E), _ramp(df, *GATE_F)))
        v_t = gate * min(V_PATH, math.sqrt(2.0 * A_PATH * rem) + 0.0005)
        v = min(v + A_PATH * dt, v_t) if v_t > v else v_t
        u = min(u1, u + v * dt)
        H = guide.point(u)
        if df < GATE_F[1]:
            guide.correct(H)
        yield pilot.action(*guide.target(H, R), gap)


def hang_plate(env, pilot: Pilot):
    P = env.plate
    p0 = pilot.grasp_now()
    g = pilot.squeeze_gap(SQUEEZE_N, pilot.gap_now())
    yield from pilot.hold(p0, pilot.origin_q, g, 0.5)
    guide = HoleGuide(env, pilot, pick_hook(env), 1.0 if P["hole"][0] < P["com_x"] else -1.0, P["hole"])
    # 1: turn about the vertical approach until the plate's length lies in the hook's plane (the wrist's last
    # joint), then carry the hole to the hover on a straight line while the plate pitches to the stub's attitude
    _, R0 = guide.plate_pose()
    R1 = guide.plate_R(TILT)
    x0, x1 = R0[:, 0] * np.array([1.0, 1.0, 0.0]), R1[:, 0] * np.array([1.0, 1.0, 0.0])
    yaw = math.atan2(float(np.cross(x0, x1)[2]), float(x0 @ x1))
    Ry = _rot(guide.ez, yaw) @ R0
    yield from _turn(pilot, p0, R0, Ry, guide.R_rel, g, TURN_S)
    H0, H1 = guide.hole_now(), guide.point(HOVER_U)
    n = max(1, int(CARRY_S / env.control_dt))
    for i in range(n):
        s_ = smooth((i + 1) / n)
        R = _slerp_R(Ry, R1, s_)
        p = H0 + (H1 - H0) * s_ - R @ guide.hole_b + R @ guide.gp_o
        yield pilot.action(p, mat_to_quat(R @ guide.R_rel), g)
    for _ in range(int(0.6 / env.control_dt)):          # dwell at the hover, the hole loop closing
        guide.correct(H1)
        yield pilot.action(*guide.target(H1, R1), g)
    guide.f0 = pilot.hand_force()
    # 2: thread down the stub
    yield from follow(guide, pilot, HOVER_U, THREAD_U, R1, g)
    p, q = guide.target(guide.point(THREAD_U), R1)
    yield from pilot.hold(p, q, g, 0.3)
    # 3, 4: open (the plate slides onto the bar), back off along the plate's normal and up, hold still
    g_open = min(pilot.max_gap, pilot.gap_now() + 2.0 * OPEN_EXTRA)
    yield from move_gap(pilot, p, q, g, g_open, 0.5)
    a = p + RETREAT_N * R1[:, 2]
    b = a + np.array([0.0, 0.0, RETREAT_UP])
    yield from pilot.move(p, a, q, g_open, 1.0)
    yield from pilot.move(a, b, q, g_open, 0.8)
    yield from still(pilot, b, q, g_open, 4.0)


def hang_keychain(env, pilot: Pilot):
    dt = env.control_dt
    p0 = pilot.grasp_now()
    g = pilot.squeeze_gap(RING_SQUEEZE_N, pilot.gap_now())
    yield from pilot.hold(p0, pilot.origin_q, g, 0.5)
    k = pick_hook(env)
    guide = HoleGuide(env, pilot, k, 1.0, np.zeros(3))
    _, R0 = guide.plate_pose()
    nh = R0[:, 2] * np.array([1.0, 1.0, 0.0])
    ex = guide.ex if float(nh @ guide.ex) > 0 else -guide.ex
    Ry = _rot(guide.ez, math.atan2(float(np.cross(nh, ex)[2]), float(nh @ ex))) @ R0
    yield from _turn(pilot, p0, R0, Ry, guide.R_rel, g, 1.0)

    def go(A, B, seconds, loop=True):
        n = max(1, int(seconds / dt))
        for i in range(n):
            H = A + (B - A) * smooth((i + 1) / n)
            if loop:
                guide.correct(H)
            yield pilot.action(*guide.target(H, Ry), g)

    path = [hook_world(env, k, x, z) for x, z in RING_PATH]
    yield from go(guide.hole_now(), path[0], CARRY_S, loop=False)
    for i, (A, B) in enumerate(zip(path, path[1:])):
        yield from go(A, B, float(np.linalg.norm(B - A)) / V_RING + 1.0)
        if i == 0:
            yield from go(B, B, SETTLE_S)
    drop = path[-1]
    p, q = guide.target(drop, Ry)
    yield from pilot.hold(p, q, g, 0.3)
    g_open = min(pilot.max_gap, pilot.gap_now() + 2.0 * RING_OPEN)
    yield from move_gap(pilot, p, q, g, g_open, 0.4)
    a = p + np.array([0.0, 0.0, RETREAT_UP])
    b = a + RETREAT_N * guide.ex
    yield from pilot.move(p, a, q, g_open, 1.0)
    yield from pilot.move(a, b, q, g_open, 0.8)
    yield from still(pilot, b, q, g_open, 4.0)


def _rot(w, ang: float) -> np.ndarray:
    """Rotation by `ang` about the unit axis w."""
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * K @ K


def _turn(pilot: Pilot, p, R0, R1, R_rel, gap: float, seconds: float):
    """Turn the held plate from R0 to R1 (about the fixed axis between them) with the grasp point held at p."""
    n = max(1, int(seconds / pilot.env.control_dt))
    for i in range(n):
        yield pilot.action(p, mat_to_quat(_slerp_R(R0, R1, smooth((i + 1) / n)) @ R_rel), gap)


def _slerp_R(R0, R1, s: float) -> np.ndarray:
    """Rotation a fraction s of the way from R0 to R1 (about the fixed axis between them)."""
    D = R0.T @ R1
    ang = math.acos(max(-1.0, min(1.0, (np.trace(D) - 1.0) / 2.0)))
    if ang < 1e-9:
        return R1.copy()
    w = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / (2.0 * math.sin(ang))
    return R0 @ _rot(w, ang * s)


def policy(env, pilot: Pilot):
    yield from (hang_keychain if env.keychain else hang_plate)(env, pilot)


if __name__ == "__main__":
    raise SystemExit(run_cli("hang_object", policy, __doc__))
