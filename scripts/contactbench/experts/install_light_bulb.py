"""Scripted expert for ``cb_install_light_bulb`` (ContactBench's in-hand expert for task 31, on DexSuite's Franka +
UMI): centre the bulb on the socket's axis, lower it onto the thread start with a light press, screw it in in wrist
strokes (grip, turn, open, turn back, regrip) until it is down on its seat and tightened (5 N of preload,
``tightened``), open, rise 70 mm and keep still for the holding probe (see ``_threads``).  The tilted hand of bulb 3 at
80 mm opens where it is (``Bulb.open_hand``) and backs off further from there (``Bulb.along``), trims only its error
across its approach axis while it slides along it (``Bulb.track``), turns on to joint 7's range where that saves a
regrasp (``Bulb.stroke``), comes in over the end of the swing back (``Bulb.turn_to``, ``Bulb.glide``) and leaves
faster (``Bulb.back_off``).  A free bulb's stroke gives up after T_FREE near the thread start, a bulb that stalls at
the socket's thread start is set down again where it is, and turned on into the window once it is stuck again where it
was set down (``Bulb.free_stroke``), and in a free bulb's stroke the yaw command turns back at most BACK_MAX
(``Bulb.step``).  A free bulb cocked in the pinch is stood upright by the hand's roll past its limit before it is set
down again (``Bulb.lower``), and a free bulb turned in the hand is centred first if its axis is off, its command moved
onto the grasp point (``Bulb.rewind``).  In a stroke a hard contact holds the trim where it is (``Bulb.track``), and a
push along the closing axis or the axis holds the turn and the height and gives way (``Bulb.gate``); a stroke that
ends loaded is unloaded before the pads open, and the open hand's moves after that pause and give way to a firm
contact (``Bulb.open_hand``, ``Bulb.unload``, ``Bulb.guarded_glide``).
Bulb 3 at 90 mm fits no pinch of the UMI (the task's ``BULB_NO_PINCH``; the UMI opens 79.4 mm): it starts on the
socket's thread, upright, the open hand above it, and the expert screws it in without a grasp, one fingertip
pressing on its top as the wrist turns (``no_pinch``).

    python scripts/contactbench/experts/install_light_bulb.py [variant tokens...] [--seed N] [--episodes N]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import math  # noqa: E402

import numpy as np  # noqa: E402

from dexsuite.environments.single.contactbench.threads import TILT_TOL  # noqa: E402
from scripts.contactbench.experts._common import Pilot, np1, smooth  # noqa: E402
from scripts.contactbench.experts._threads import (  # noqa: E402
    BACK_OFF, BLEED, DEG, DROP_TOL, E_AHEAD, F_BLEED, F_FREEZE, F_LIGHT, F_TOUCH, GIVE_C, GIVE_Z, J7_LOW, J7_REACH,
    J7_SAFE, KI, KL, LAG_STOP, LEAN_DEAD, LEAN_MAX, LEAN_STEP, NEAR, PRELOAD, RADIAL_GO, RETREAT, REWIND_LIFT,
    REWIND_RATE, RISE_TOL, SIDE, STALL_T_NEAR, STROKE, SWING_RATE, T_BACK, T_HOLD, T_OPEN, T_OUT, T_RESEAT, T_RISE,
    T_SEATED, T_SETTLE, T_STILL, TILT_GO, TRIM_MAX, TRIM_STEP, Hand, Screwing, rot2, run, wrap)

REGRASP_OFF = BACK_OFF + 0.010  # m, (tilted hand) the regrasp's back-off along the approach axis (``Bulb.along``)
ROOM = 40.0 * DEG              # rad, (tilted hand) the turn a stroke of STROKE has left to joint 7's J7_SAFE (it ends
                               # at 91-96 deg, 44 deg of turn short of it: measured, bulb 3 at 80 mm; ``Bulb.stroke``)
T_COME = 2 * T_BACK            # s, (tilted hand) the guarded come-in, over the end of the swing back (``Bulb.turn_to``;
                               # _threads: after it, as long); a shorter swing back is slowed to it
T_LEAVE = 2.0                  # s, (tilted hand) the back-off at the release (``Bulb.back_off``; _threads: T_OUT)
DZ_SAFE = 0.003                # m, (tilted hand) the largest height reset done as _threads does (``Bulb.regrasp``; they
                               # measure -2.3 to +1.5 mm, none touching: bulb 3 at 80 mm, seeds 0-2, 107, 113) ...
RESET_RATE = 0.005             # m/s, ... a larger one goes at this on average, guarded and sliding ...
LAG_CLOSE = 0.001              # m, ... and the pads close once the grasp point is this close to its target ...
T_CATCH = 1.0                  # s, ... or this long after it
T_FREE = 20.0                  # s, (free part) a stroke's time near the thread start at most (``Bulb.free_stroke``):
                               # the strokes that engaged the thread spent 15 s there at most (108 starts, seeds 1-2
                               # and 100-114, all bulbs and leads)
WALL = 0.0005                  # m, (free part) the static part's thread start, where a free part gets stuck, reaches
                               # this far under the capture's window (``Bulb.at_wall``): first strokes stalled there
                               # 0.09-0.39 mm under it at t4 (seed 100, start phases 0 and 15 deg, all bulbs) and
                               # 0.42-0.49 mm at t2 (bulb 3 at 80 mm, seed 2, the start phase shifted 15-20 deg)
STUCK_TURN = 2.0 * DEG         # rad, (free part) turned on less than this in STALL_T_NEAR there, its holds counted, the
                               # part is stuck (``Bulb.free_stroke``)
OFF_WALL, T_OFF_WALL = 2.0, 0.3   # x the thread's radial clearance, s: the part's axis this far off for this long
                               # there, it is being pushed over the thread start and cannot engage
                               # (``Bulb.free_stroke``)
N_WALL = 2                     # (free part) a stroke sets the part down again where it is stuck at most this often
PLACE = 10.0 * DEG             # rad, (free part) stuck again within this of where it was set down in the stroke (its
                               # own reseats or ``Bulb.free_stroke``'s), the part is turned on into the window instead
                               # (``Bulb.rewind_goal``): bulb 2 at 55 mm (t2, seed 101, start phase 90 deg) was set
                               # down 2-3 times within 1.6 deg of each place, the places 6-8 deg apart
BACK_MAX = 30.0 * DEG          # rad, (free part) the yaw command turns back at most this far from the furthest it has
                               # turned on in a stroke (``Bulb.step``)
ROLL_HANG = 2 * LEAN_MAX       # rad, (free part) the hand's roll at most while a part cocked in the pinch hangs there
                               # (``Bulb.lower``; _threads: LEAN_MAX, at which bulb 2 at 55 mm hung 1.3 deg tilted,
                               # cocked about 4.3 deg in the pinch)
# ── the force gates (``Bulb.track``, ``Bulb.gate``, ``Bulb.open_hand``) ──────────────────────────────────────────────
# On the wrist force over 10 ms, as the task's peak limit (40 N) reads it before each action, along the commanded
# closing axis (f_c, horizontal at the yaw command) and the axis (f_z), unless noted.  Bulb 3 at 80 mm (t3, seed 112):
# in a free bulb's stroke the trim bled back to its value at the catch, 6.25 s and 128 deg of turn before, and pushed
# the wrist 4.4 mm along the closing axis into the loaded pad, its finger on its open stop (13 to 55 N); the
# admittance's world-fixed offset turned into that axis with the hand (66 N); and the open hand kept the push in its
# trim and dragged the pad on the bulb as it backed off (92 N; the run: 108.6 N, 147.4 N raw).  Measured without a
# push, as each run's maximum in a stroke's own steps (median / p90 / max): 208 scan starts (bulb 3 at 80 mm at t2 to
# t4, bulb 2 at 55 mm and bulb 3 at 70 mm at t2; seeds 0-2 and 100-198; each until the bulb had been engaged 8 s) and
# 18 full runs (bulb 3 at 80 mm, t2, seeds 100-111, 129 and 145; the other bulbs, seeds 1-2)
F_TRIM_HOLD = F_BLEED          # N, the hand force Screwing.track reads (instantaneous): from this a stroke's own step
                               # holds the trim where it is, where track would bleed it back (``Bulb.track``; not bled,
                               # seed 112 stayed at 13.2 N).  Run maxima 9.8 / 12.1 / 14.3 N (scan) and 11.7 / 15.2 /
                               # 17.4 N (full): it holds on 21 scan starts and 7 full runs, where the bleed acted
F_GATE_C = 12.0                # N, |f_c| from which the hand pushes the bulb (``Bulb.gate``).  Run maxima 3.7 / 6.4 /
                               # 11.7 N (scan) and 5.2 / 7.6 / 12.04 N (full: seed 145's one-pad state at 57.65 s, the
                               # one it fires on); seed 112's push 72 N
F_GATE_Z = 15.0                # N, |f_z| the same.  Run maxima 7.0 / 9.8 / 12.0 N (scan: the axial screwing load) and
                               # 9.9 / 11.3 / 13.0 N (full: seed 145 after a close); seed 112's push 14.7 N: it fires
                               # on none
F_UNGATE = 8.0                 # N, each gate off under this (F_FREEZE)
F_TURN_STOP = 20.0             # N, |f| from which the yaw command holds as well.  Run maxima 9.5 / 11.4 / 12.7 N (scan)
                               # and 11.0 / 12.3 / 17.4 N (full); seed 112's push 73 N, the one it fires on.  The yaw
                               # lead's tangential load, 8.1 / 9.5 / 11.0 N (scan) and 8.8 / 10.0 / 12.7 N (full), is
                               # not gated otherwise
GIVE_GATE = GIVE_C             # m/N per control step, the command's give along the closing axis to f_c while gated or
                               # unloading (the stroke's own give along it needs both pads on the bulb: seed 112's push
                               # was on one)
F_UNLOAD = 8.0                 # N, |(f_c, f_z)| at a stroke's end from which the hand is unloaded before the pads open
                               # (``Bulb.unload``; the yaw lead's load goes as they open).  At the 258 ends: median
                               # 3.2, p90 5.3, max 10.8 N; at this or more 2: t3p5 seed 113 at 17.15 s (9.79 N) and t2
                               # seed 145 at 58.7 s (10.79 N); t2 seed 129's 7.98 N at 97.7 s stays under it; seed
                               # 112's push 65 N ...
F_UNLOADED = 3.0               # N, ... unloaded under this (F_LIGHT) ...
T_UNLOAD_MAX = 0.5             # s, ... or after this
F_GUARD = 8.0                  # N, |f| on the open hand after an unload from which its moves pause and give way
                               # (``Bulb.guarded_glide``): in the runs above the open hands' centring, back-off and rise
                               # met 2.6 N at most (seed 145's centring); seed 112's back-off 92 N ...
T_GUARD = 1.0                  # s, ... at most this long in all in each move
Z = np.array([0.0, 0.0, 1.0])
# ── the press (``NoPinch``) ──────────────────────────────────────────────────────────────────────────────────────
# the IK's settings for NoPinch: the dial expert's posture cost (0.1 on joints 1-6, none on joint 7, so joint 7 alone
# turns the hand about its axis) and position tolerance, and 0.3 rad per joint per solve (make_env: 0.15).  Each solve
# starts from the measured joints, and joint 7 lags its target 0.1 rad per rad/s, so at 0.86 rad/s it needs 0.13 rad a
# solve: capped at 0.15, the IK took the rest from joints 1-3 and 5 (0.2-0.35 rad/s for 0.1 s), and the jerk met the
# bulb with 40-68 N (t4 seed 105)
NO_PINCH_ARM = {"posture_cost": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0], "pos_tol": 5e-5, "max_joint_step": 0.3}
PRESS_GAP = 0.072              # m between the pad faces: the finger frames' tips 36-40 mm from the bulb's axis with the
                               # hand on it (the rim at 44.4 mm, its edge rounding off from 42 mm)
N_RUN = 10.0                   # N, the press while turning (the frames' tips slip at 0.025 N m per N of press,
                               # measured; the thread needs 0.0077 N m per N of axial load).  At 8 N, joints 1 and 3
                               # counter-rotating at up to 0.81 rad/s took it to 0.79 N, under the task's PRESS_N, for
                               # 12 ms while the tip still turned the bulb: 0.69 deg of turned_by_contact's 1 deg of
                               # free turn (t3p5 seed 103); at 10 N its lowest was 2.3 N (measured)
N_TIGHT = 10.0                 # N, the press once seated: TAU_GOAL from one tip 34 mm from the axis
N_MAX = 14.0                   # N, raised by 2 N while the hand slips SLIP_MORE ahead of a seated bulb
PRESS_RATE = 20.0              # N/s, the press's rise
F_TOP = 0.3                    # N up on the hand: the fingertips touch the bulb's top
F_LOW = 0.4                    # x the press: under this the stroke stops turning until the press is back
GERR_OK = 0.001                # m, the grasp point's sideways error at most before coming down
G_Z = 6e-6                     # m/N per control step, the vertical admittance (the press is 25-50 N/mm stiff)
OFFSET = 0.003                 # m, the hand off the bulb's axis along its closing axis, the offset turning with it: the
                               # fingertip 34 mm from the axis carries the press; the other, 40 mm from it, is over a
                               # part of the cone 1.1 mm lower, clear.  (Centred, the two tips were level and the press
                               # rocked from one to the other: the one coming down met the bulb with up to 27 N, t4
                               # seed 115)
APPROACH = 0.006               # m/s, down to CLEAR above the bulb's top
CLEAR = 0.0004                 # m, ... then creep until the touch
CREEP = 0.0008                 # m/s (at 2 mm/s the arm's lag met the top with 20 N within one control step)
LIFT = 0.003                   # m, the fingertips lift off to turn back
TURN_RATE = 1.2                # rad/s, the stroke's command, clockwise, at most LEAD ahead of the hand's measured yaw
LEAD = 0.16                    # rad (joint 7 lags its command 0.1 rad per rad/s: the stroke turned at 1.07-1.08 rad/s)
BACK_RATE = 1.5                # rad/s, the turn back's command, counter-clockwise in the air, at most LEAD_BACK ahead
LEAD_BACK = 0.22               # rad (the turn back ran at 1.45-1.47 rad/s, the grasp point within 0.23 mm)
ACC = 2.5                      # rad/s^2, both
DESCEND = 0.45                 # rad of the turn back left: from here the hand comes down toward the next touch
SEAT_NEAR = 0.35               # rad of turn left to the seat (the bulb's height over it / L): from here ...
SEAT_APPROACH = 0.25           # rad/s at most (the seat stops the bulb at once: at 0.67 rad/s the hand's
                               # momentum gave 33 N on one physics step, 19 N over 10 ms)
SEAT_RATE = 3.0 * DEG          # rad/s, the command once seated, while the torque about the axis is under ...
TAU_GOAL = 0.180               # N m.  (Turning on at 10 deg/s, the hand's lag of 0.1 rad per rad/s still coming in,
                               # the stalled bulb took 0.43-0.47 N m, the wrist 23-25 N, t2 seed 0, t3p5 seed 2)
J7_HI, J7_LO = 2.81, -2.83     # rad: a stroke's command ends where joint 7 settles here, the turn back's there (its
                               # limits are +-2.90: three turns in the air whose command ran joint 7 into one lost
                               # the grasp point by 187-358 mm)
TAU_SEAT = 0.150               # N m about the axis: the seat torque (ContactBench: pad torque >= 150 mN m) ...
T_STALL, STALL = 0.15, 1.0 * DEG   # ... with the bulb turning less than this in this long, down on its seat, and
                                   # the thread's own preload at PRELOAD: the seat's load less the bulb's weight and
                                   # the press (the thread model remembers the seat's largest load, the press included:
                                   # 10 N pressed on a seated bulb with no torque left 10.76 N of preload, measured;
                                   # t4 seed 105 stalled 5 um above the seat on a remembered 19.8 N, and crept down
                                   # in 2.5 s more)
SLIP_MORE = 6.0 * DEG          # the hand this far ahead of a seated bulb without the seat torque: press harder
T_LOAD, T_UNLOAD, T_LIFT = 0.25, 0.2, 0.25   # s
T_TIGHT_HOLD = 0.3             # s held pressing once tightened, before unloading
MAX_STROKES = 12


class NoPinch:
    """Screw in a bulb no pinch fits by pressing the open fingertips on its top and turning the wrist.
    ``phase`` and ``dbg`` describe the current step.

    The fingers close to a 72 mm gap with the hand 3 mm off the bulb's axis along its closing axis: one finger frame's
    tip comes over the bulb's top 34 mm from its axis (a 10-11 deg cone there; the rim is at 44.4 mm), the other 40 mm
    from it, where the cone is lower, clear.  The hand comes down until the wrist feels 0.3 N, presses 10 N (a vertical
    admittance on the wrist force) and turns the wrist clockwise about the bulb's axis: friction at the one fingertip
    turns the bulb with the hand, and the hand follows the bulb down the thread.  A stroke runs joint 7 from -2.83 to
    +2.81 rad (its limits are +-2.90); then the hand unloads, lifts 3 mm and turns back counter-clockwise in the air
    (the thread is self-locking: the bulb stays put), coming down over the turn back's last 0.45 rad, and touches again.
    Over the last 0.35 rad before the seat the turn slows to 0.25 rad/s.  When the seat stops the bulb the yaw command
    goes back to the hand's measured yaw, the press holds at 10 N and the command turns on at 3 deg/s while the contact
    torque about the bulb's axis is under 180 mN m, until the bulb is stalled under 150 mN m (ContactBench's seat
    torque), down on its seat (its lift under 0), with the thread's own preload at 5 N; the hand then holds 0.3 s,
    unloads, rises 70 mm and keeps still for the holding probe.
    """

    def __init__(self, env, pilot: Pilot):
        self.env, self.pilot, self.H = env, pilot, Hand(env, pilot)
        self.dt = env.control_dt
        S = env.start
        self.axis = np.asarray(S.axis_p[0], float)
        self.L = float(S.L)
        self.psi = self.H.yaw()
        gp = pilot.grasp_now()
        self.z = float(gp[2])
        self.lat = 0.0                         # m along the closing axis, the offset (OFFSET once the fingers close)
        self.n_ref = 0.0
        self.z_rel = None                      # the grasp target at the touch, less the bulb's lift then
        self.c0 = 0.0                          # joint 7 plus the hand's yaw at rest (``j7_plus_yaw``)
        self.phase, self.dbg = "start", {}
        self.tightened = False
        self.tau_peak = 0.0
        self.weight = float(env.geo.mass) * 9.81

    # ── measured ──
    def force(self) -> np.ndarray:
        """The wrist force (world, N): the gripper's net contact force over the last 10 ms (the base's window, as a
        wrist force/torque sensor reads it)."""
        return np1(self.env._wrist_buf.mean(1))[:3]

    def closing(self) -> np.ndarray:
        return np.array([math.cos(self.psi), math.sin(self.psi), 0.0])

    def axis_torque(self) -> float:
        """The fingertips' torque on the bulb about its axis (N m, + counter-clockwise from above), from the contacts
        between the gripper and the bulb."""
        env, S = self.env, self.env.start
        hand = env.robot.hand_ent
        c = hand.get_contacts(with_entity=env.pair.entity if S.engaged[0] else env.free.entity)
        if not c or c["position"].numel() == 0:
            return 0.0
        pos = np1(c["position"]).reshape(-1, 3)
        fa, fb = np1(c["force_a"]).reshape(-1, 3), np1(c["force_b"]).reshape(-1, 3)
        la = np1(c["link_a"]).reshape(-1)
        on_a = (la >= hand.link_start) & (la < hand.link_end)
        f_hand = np.where(on_a[:, None], fa, fb)
        return float(np.cross(pos - self.axis, -f_hand)[:, 2].sum())

    def dome_clearance(self) -> float:
        """How far the fingertips are above the bulb's top (m): every collision vertex of the fingers within 3 mm of
        their lowest, against the bulb's convex hull (its reflector is one convex piece) straight below it, at the
        measured poses."""
        import trimesh

        from scripts.contactbench.experts._common import quat_to_mat

        env, H = self.env, self.H
        R = quat_to_mat(np.asarray(H.st("part_quat"), float))
        hull = trimesh.convex.convex_hull(np.asarray(H.st("part_pos"), float) + env.geo.verts @ R.T)
        hand = env.robot.hand_ent
        tips = np.concatenate([np1(g.get_verts()).reshape(-1, 3) for lk in hand.links if lk.name != "hand"
                               for g in lk.geoms])
        tips = tips[tips[:, 2] < tips[:, 2].min() + 0.003]
        o = tips.copy()
        o[:, 2] = hull.bounds[1, 2] + 0.01
        loc, ray, _ = hull.ray.intersects_location(o, np.tile(-Z, (len(o), 1)))
        if not len(loc):
            return 0.0
        top = np.full(len(o), -np.inf)
        np.maximum.at(top, ray, loc[:, 2])
        hit = np.isfinite(top)
        return float((tips[hit, 2] - top[hit]).min())

    # ── one control step ──
    def step(self, gap: float = PRESS_GAP, press: bool = True):
        """The action for the command (the grasp point ``lat`` off the bulb's axis along the closing axis, at ``z``,
        the hand pointing down at yaw ``psi``), then the measurements folded in: the IK's sideways error into the
        pilot's trim and, pressing, the vertical admittance on the wrist force toward ``n_ref`` (the hand also follows
        the bulb's measured descent)."""
        pil, H = self.pilot, self.H
        lift0 = H.st("lift")
        c = self.closing()
        target = np.r_[self.axis[:2] + self.lat * c[:2], self.z]
        yield pil.action(target, pil.quat_for(-Z, c), gap)
        f = self.force()
        e = KI * (H.grasp() - (pil.last_p + pil.bias))
        e[2] = 0.0
        n = float(np.linalg.norm(e))
        if n > TRIM_STEP:
            e *= TRIM_STEP / n
        pil.trim = pil.trim - e
        n = float(np.linalg.norm(pil.trim))
        if n > TRIM_MAX:
            pil.trim *= TRIM_MAX / n
        if press:
            self.z += G_Z * (float(f[2]) - self.n_ref) + (H.st("lift") - lift0)
        self.dbg = {"f": f, "lat": self.lat, "z": self.z, "n_ref": self.n_ref}

    # ── phases ──
    def close_fingers(self, t: float = 0.5):
        self.phase = "close"
        g0, n = self.pilot.gap_now(), max(1, int(t / self.dt))
        for k in range(n):
            self.lat = OFFSET * smooth((k + 1) / n)
            yield from self.step(g0 + (PRESS_GAP - g0) * smooth((k + 1) / n), press=False)

    def touch_goal(self) -> float:
        """The command's height CLEAR above the bulb's top: the first time from the geometry, then from the last
        touch, less the bulb's descent since."""
        if self.z_rel is None:
            return self.z - self.dome_clearance() + CLEAR
        return self.z_rel + self.H.st("lift") + CLEAR

    def touch(self):
        """Down onto the bulb's top: once the grasp point is within GERR_OK of its command sideways, at APPROACH to
        ``touch_goal``, then at CREEP until the wrist feels F_TOP."""
        self.phase = "touch"
        H, pil = self.H, self.pilot
        for _ in range(int(1.0 / self.dt)):
            e = H.grasp() - (pil.last_p + pil.bias)
            if math.hypot(float(e[0]), float(e[1])) < GERR_OK:
                break
            yield from self.step(press=False)
        goal = self.touch_goal()
        while self.z > goal:
            self.z = max(goal, self.z - APPROACH * self.dt)
            yield from self.step(press=False)
        for _ in range(int(3.0 * CLEAR / CREEP / self.dt) + 40):
            if float(self.force()[2]) > F_TOP:
                break
            self.z -= CREEP * self.dt
            yield from self.step(press=False)
        self.z_rel = self.z - H.st("lift")

    def load(self, n_to: float, t: float = T_LOAD):
        self.phase = "load"
        n0, n = self.n_ref, max(1, int(t / self.dt))
        for k in range(n):
            self.n_ref = n0 + (n_to - n0) * smooth((k + 1) / n)
            yield from self.step()

    def j7_plus_yaw(self) -> float:
        """Joint 7 plus the hand's measured yaw (joint 7 rising turns the hand clockwise).  At rest the IK's posture
        cost holds the other joints where they started, so this is constant, and the yaw command at which joint 7
        settles at a given value is this less that value (while the hand turns, the other joints take a few degrees of
        it, and give them back once it stops)."""
        return self.H.j7() + self.H.yaw(self.psi)

    def turn(self, v: float, sign: float, room: float, want: float, lead: float) -> float:
        """One step of the yaw command: the rate ``v`` toward ``want`` at ACC (stopping within ``room``, the command's
        joint-7 travel left), the command ``psi`` moved by it the ``sign`` way (-1: clockwise), at most ``lead`` ahead
        of the hand's measured yaw.  Returns the new rate."""
        room = max(room, 0.0)
        want = min(want, math.sqrt(2.0 * ACC * room))
        v = min(want, v + ACC * self.dt) if v < want else max(want, v - 2.0 * ACC * self.dt)
        y = self.H.yaw(self.psi)
        nxt = self.psi + sign * min(v * self.dt, room)
        self.psi = max(nxt, y - lead) if sign < 0 else min(nxt, y + lead)
        return v

    def stroke(self):
        """Turn clockwise (joint 7 rising) at TURN_RATE, pressing N_RUN, until the command reaches where joint 7
        settles at J7_HI or the bulb is seated and tightened; the turn stops while the press is under F_LOW of its
        command.  Seated, the command goes back to the hand's measured yaw, the press rises to N_TIGHT and the
        command turns on at SEAT_RATE while the torque about the axis is under TAU_GOAL; tightened is the seat torque
        TAU_SEAT with the bulb stalled (STALL in T_STALL), down on its seat (its lift under 0: seated alone allows
        1 deg of turn above it) and the thread's own preload at PRELOAD."""
        H, dt = self.H, self.dt
        self.phase = "stroke"
        t, v = 0.0, 0.0
        hist = []                               # (t, bulb yaw) over the last T_STALL
        psi_seat, n_goal, tau = None, self.n_ref, 0.0
        self.c0 = self.j7_plus_yaw()            # the hand has been still since the turn back
        psi_end = self.c0 - J7_HI
        for _ in range(int(40.0 / dt)):
            room = self.psi - psi_end
            if room <= 0.002:
                return
            t += dt
            seated = H.seated
            if seated and psi_seat is None:
                self.psi, v = H.yaw(self.psi), 0.0       # the seat has stopped the bulb: the hand's lag let go
                psi_seat, n_goal = self.psi, max(n_goal, N_TIGHT)
                self.phase = "tighten"
            if self.n_ref < n_goal:
                self.n_ref = min(n_goal, self.n_ref + PRESS_RATE * dt)
            want = SEAT_RATE if seated else TURN_RATE
            if not seated and H.st("lift") < SEAT_NEAR * self.L:
                want = min(want, SEAT_APPROACH)
            if float(self.force()[2]) < F_LOW * self.n_ref or (seated and tau >= TAU_GOAL):
                want = 0.0
            v = self.turn(v, -1.0, room, want, LEAD)
            yield from self.step()
            if seated:
                tau = -self.axis_torque()
                self.tau_peak = max(self.tau_peak, tau)
                hist.append((t, H.st("yaw")))
                while hist and hist[0][0] < t - T_STALL:
                    hist.pop(0)
                stalled = len(hist) > 1 and abs(hist[-1][1] - hist[0][1]) < STALL and hist[-1][0] - hist[0][0] >= \
                    T_STALL - 1.5 * dt
                own = H.preload - self.weight - float(self.force()[2])
                self.dbg["tau"], self.dbg["own"] = tau, own
                if tau >= TAU_SEAT and stalled and own >= PRELOAD and H.st("lift") < 0.0:
                    self.tightened = True
                    return
                if psi_seat - self.psi > SLIP_MORE and n_goal < N_MAX:
                    psi_seat, n_goal = self.psi, min(N_MAX, n_goal + 2.0)

    def unload(self, t: float = T_UNLOAD):
        self.phase = "unload"
        n0, n = self.n_ref, max(1, int(t / self.dt))
        for k in range(n):
            self.n_ref = n0 * (1.0 - smooth((k + 1) / n))
            yield from self.step()

    def lift(self, dz: float, t: float):
        self.phase = "lift"
        z0, n = self.z, max(1, int(t / self.dt))
        for k in range(n):
            self.z = z0 + dz * smooth((k + 1) / n)
            yield from self.step(press=False)

    def turn_back(self):
        """Back counter-clockwise in the air at BACK_RATE, the command to where joint 7 settles at J7_LO; over the
        last DESCEND of it the hand comes down at APPROACH to CLEAR above ``touch_goal`` (the touch then does the
        rest)."""
        self.phase = "back"
        v = 0.0
        psi_end = self.c0 - J7_LO               # (the other joints still give back what they took in the stroke)
        for _ in range(int(20.0 / self.dt)):
            room = psi_end - self.psi
            if room <= 0.002:
                return
            if room < DESCEND:
                self.z = max(self.touch_goal() + CLEAR, self.z - APPROACH * self.dt)
            v = self.turn(v, 1.0, room, BACK_RATE, LEAD_BACK)
            yield from self.step(press=False)

    def release(self):
        self.phase = "hold"
        for _ in range(int(T_TIGHT_HOLD / self.dt)):
            yield from self.step()
        yield from self.unload(0.3)
        self.phase = "rise"
        z0, n = self.z, max(1, int(T_RISE / self.dt))
        for k in range(n):
            self.z = z0 + RETREAT * smooth((k + 1) / n)
            yield from self.step(press=False)
        self.phase = "still"
        for _ in range(int(T_STILL / self.dt)):
            yield from self.step(press=False)

    def run(self):
        yield from self.close_fingers()
        for _ in range(MAX_STROKES):
            yield from self.touch()
            yield from self.load(N_RUN)
            yield from self.stroke()
            if self.tightened:
                break
            yield from self.unload()
            yield from self.lift(LIFT, T_LIFT)
            yield from self.turn_back()
        yield from self.release()


def no_pinch(env, pilot: Pilot):
    """A bulb no pinch of the UMI fits, on the socket's thread: screwed in without a grasp (``NoPinch``)."""
    yield from NoPinch(env, pilot).run()


def tightened(hand) -> bool:
    """Done: seated and tightened (PRELOAD), the bulb down on its seat.  On the seat the task's preload is the seat's
    load; in the 1 deg band above it (seated all the same) it is the thread's axial load, which the wrist's twist
    alone takes past PRELOAD, and a bulb let go there is left loose (no preload once the twist is off) unless its turn
    carries it on.  Bulb 3 at 80 mm, 3 of 51 episodes (t2 and t2p5 seed 102, t3p5 seed 111): done 0.004-0.009 mm above
    the seat at 6.3-9.2 N; only the turn left in the hand's lag, over the hold before the pads opened, set them down."""
    return hand.seated and hand.preload >= PRELOAD and hand.st("lift") < 0.0


class Bulb(Screwing):
    """The thread experts' screwing (``_threads.Screwing``) with the tilted hand's (bulb 3 at 80 mm, the task's
    ``grip_lean``) trim, opening, strokes, swing back, come-in, height reset and leaving changed, the others' as they
    are; and a free bulb's stroke bounded near the thread start, the bulb set down again where it stalls there and
    turned on into the window where it stalls again (``free_stroke``, ``rewind_goal``), its yaw command's return
    bounded (``step``), the bulb stood upright by the hand's roll past its limit when it hangs cocked in the pinch
    (``lower``, ``track``, ``axes``), and centred and its command moved onto the grasp point before it is turned in the
    hand (``rewind``, ``rebase``); and in a stroke's own steps the trim held under a hard contact (``track``) and the
    turn and the height held, the hand giving way, while it pushes the bulb (``gate``), and a stroke that ends loaded
    unloaded before the pads open (``open_hand``, ``unload``), the open hand's moves after that guarded (``glide``,
    ``release``)."""

    sliding = False                # the open tilted hand slides along its approach axis (``track``)
    slowed = False                 # the last swing back was slowed to T_COME (``turn_to``)
    reseating = False              # a reseat is running (``reseat``)
    furthest = None                # rad: the yaw command's furthest on in a free part's stroke (``step``)
    seats = None                   # rad: the part's yaw where each reseat began in a free part's stroke (``reseat``)
    ahead = None                   # m: where a free part stuck at the thread start sat under the window, its height
                                   # above the helix at the yaw it is turned from (``free_stroke``, ``rewind_goal``)
    extra = 0.0                    # rad: the hand's roll past LEAN_MAX (``lower``, ``axes``), until the pads next open
    uncocking = False              # a cocked free part hangs to be stood upright (``lower``, ``track``)
    stroking = False               # a stroke is running (``stroke``) ...
    stroke_step = False            # ... and this step is its own, not a reseat's (``step``, ``track``)
    gate_c = gate_z = False        # the gates along the closing axis and the axis are on (``gate``)
    psi_cmd = z_cmd = None         # rad, m: the last step's yaw and height commands (``step``, ``gate``)
    unloading = False              # a loaded stroke's end is being unloaded (``unload``, ``track``)
    guard_off = False              # the pads opened after an unload: the open hand's moves are guarded (``glide``)
    fired = None                   # {gate: control steps}: the gates' firings so far (``fire``; an unload counts one)

    def force(self) -> np.ndarray:
        """The wrist force (world, N) over the last 10 ms, as the task's peak limit reads it (as ``NoPinch.force``)."""
        return np1(self.env._wrist_buf.mean(1))[:3]

    def gated_parts(self) -> tuple[float, float, np.ndarray]:
        """The wrist force (``force``) along the commanded closing axis (f_c) and the axis (f_z), and the force."""
        f = self.force()
        return float(f @ self.closing()), float(f[2]), f

    def fire(self, gate: str) -> None:
        """Count a control step of ``gate`` in ``fired``."""
        self.fired = self.fired or {}
        self.fired[gate] = self.fired.get(gate, 0) + 1

    def track(self) -> None:
        """As ``Screwing.track``, but while the open tilted hand slides along its approach axis (``sliding``: backing
        off, coming in) the trim takes only its tracking error across that axis.  Along it the error is the arm's lag
        behind the move (4.5 mm backing off over T_BACK, 8.6 mm coming in over 1 s), which took most of TRIM_STEP and
        left the error across it nearly alone: backing off, the arm lagged 0.5-1.5 mm toward the upper pad, and the
        lower pad, 1.3 mm off the reflector after the centring, came within 0.05 mm of it or touched it (45 N raw);
        and the lag taken in drove the hand on past the move's end, 7 mm past where it came in to over 1 s, onto the
        bulb (40 N raw; measured, bulb 3 at 80 mm, seeds 100-111).  In a stroke's own steps and while a loaded stroke's
        end is unloaded (``stroke_step``, ``unloading``), a hard contact (F_TRIM_HOLD) holds the trim where it is:
        ``Screwing.track`` bleeds it back to its value at the last light contact, which can be far back in the stroke,
        and from there it pushes the hand into the bulb (see F_TRIM_HOLD)."""
        if not self.sliding:
            hold = self.stroke_step or self.unloading
            trim = self.pilot.trim.copy() if hold else None
            super().track()
            if hold and float(np.linalg.norm(self.pilot.hand_force())) >= F_TRIM_HOLD:
                self.pilot.trim = trim
                self.fire("a")
            if self.uncocking:
                self.unroll()
            return
        pil = self.pilot
        f = float(np.linalg.norm(pil.hand_force()))
        self.supported = self.press() > F_TOUCH
        if f < F_LIGHT:
            self.trim_ok = pil.trim.copy()
        if f >= F_BLEED:
            pil.trim = pil.trim + BLEED * (self.trim_ok - pil.trim)
            return
        if f >= F_FREEZE:
            return
        a, lag = self.axes()[0], self.lag()
        e = KI * (lag - float(lag @ a) * a)
        n = float(np.linalg.norm(e))
        if n > TRIM_STEP:
            e *= TRIM_STEP / n
        pil.trim = pil.trim - e
        n = float(np.linalg.norm(pil.trim))
        if n > TRIM_MAX:
            pil.trim *= TRIM_MAX / n

    def open_hand(self, hold: float):
        """As ``Screwing.open_hand``, but the tilted hand takes its tracking error into its command after the hold, the
        trim the difference, so that it opens where it is.  While the pads pinch the bulb the trim leaves the height
        alone (``Screwing.track``), and over a stroke the arm's height lag grows to 6 mm.  Once the pads were open the
        trim took it out at 5 mm/s, after the centring had been worked out, and the hand rose along its tilted closing
        axis: its lower pad came 0.26 mm closer to the reflector per mm of lag, and backed off along the reflector's
        side at that (measured, bulb 3 at 80 mm, seeds 100-111: it touched the reflector in 90 of 268 regrasps, 69 of
        the 73 with 3.5 mm of lag or more, up to 127 N raw; at the release 0.03 mm off it at 4.8 mm of lag, and with the
        done one control step later the pad dragged on it, 38 N raw, and the hand never rose clear).  A stroke that ends
        loaded, |(f_c, f_z)| at F_UNLOAD (``gated_parts``), is unloaded first (``unload``): the trim then takes
        the arm's own error, not the push (seed 112, see F_TRIM_HOLD: the 7.7 mm of push it kept dragged the pad on
        the bulb as the hand backed off, 92 N), and the open hand's moves after that are guarded (``guard_off``)."""
        self.guard_off = math.hypot(*self.gated_parts()[:2]) >= F_UNLOAD
        if self.guard_off:
            yield from self.unload()
        if not self.lean0:
            g_open = yield from super().open_hand(hold)
            self.extra = 0.0
            return g_open
        for _ in range(int(hold / self.dt)):
            yield from self.step()
        self.onto_hand()
        g_open = yield from super().open_hand(0.0)
        self.extra = 0.0
        return g_open

    def onto_hand(self) -> None:
        """The command onto the measured grasp point, the trim the difference: the arm's command, and so the hand, stays
        where it is, and the trim has no tracking error left to take in."""
        self.fold()
        e = self.H.grasp() - self.target()
        self.delta = self.delta + rot2(-self.psi) @ e[:2]
        self.z += float(e[2])
        self.pilot.trim = self.pilot.trim - e

    def unload(self):
        """Take a loaded stroke's end off the bulb before the pads open (``open_hand``): the command onto the hand
        (``onto_hand``), then giving way along the closing axis (GIVE_GATE) and the axis (GIVE_Z) to the 10 ms force
        each step until |(f_c, f_z)| is under F_UNLOADED, T_UNLOAD_MAX at most, the trim held under a hard contact
        (``track``), and onto the hand again.  The yaw command stays: the yaw lead's load goes as the pads open."""
        self.fire("c")
        self.unloading = True
        try:
            self.onto_hand()
            for _ in range(max(1, int(T_UNLOAD_MAX / self.dt))):
                fc, fz = self.gated_parts()[:2]
                if math.hypot(fc, fz) < F_UNLOADED:
                    break
                self.delta = self.delta + GIVE_GATE * fc * (rot2(-self.psi) @ self.closing()[:2])
                self.z += GIVE_Z * fz
                yield from self.step()
            self.onto_hand()
        finally:
            self.unloading = False

    def along(self, delta: np.ndarray, z: float, d: float) -> tuple[np.ndarray, float]:
        """As ``Screwing.along``, but the tilted hand's regrasp distance, BACK_OFF either way, is REGRASP_OFF.  Opened
        where it is (``open_hand``), it starts the back-off up to 6 mm short of its target along the approach axis (the
        stroke's height lag), and backed off BACK_OFF from there, its lower pad kept within 0.4-1.2 mm of the bulb in
        the worst swings back and touched it twice (15.8 and 6.6 N raw); backed off from its target, 5 mm further, it
        stayed clear of it in all 295 swings measured (bulb 3 at 80 mm, seeds 100-121)."""
        if self.lean0 and abs(d) == BACK_OFF:
            d = math.copysign(REGRASP_OFF, d)
        return super().along(delta, z, d)

    def stroke(self):
        """As ``Screwing.stroke``, but the tilted hand's stroke on the thread that ended on its turn (STROKE) goes on
        to joint 7's J7_SAFE, ROOM more, where the strokes after it, STROKE + ROOM each at most, would otherwise need
        one more to screw the bulb down (the turn left: its lift over the thread's lead): a regrasp costs 11 s, a swing
        back ROOM longer 1 s.  So it goes on as late as it can and still screws the bulb down in the fewest strokes,
        and finishes a bulb within ROOM of its seat without a regrasp.  Its own steps are gated (``stroking``,
        ``step``, ``gate``)."""
        self.stroking, self.gate_c, self.gate_z = True, False, False
        try:
            stalled = yield from (super().stroke() if self.H.engaged else self.free_stroke())
            H, n = self.H, STROKE + ROOM
            if self.lean0 and not stalled and H.engaged and not self.done(H):
                turn = H.st("lift") / self.env.start.L
                if turn < ROOM or math.ceil((turn - ROOM) / n) < math.ceil(turn / n):
                    stalled = yield from super().stroke()
        finally:
            self.stroking = False
        return stalled

    def free_stroke(self):
        """``Screwing.stroke`` for a free part, bounded near the thread start.  Once the part has been in the stroke's
        near band (from NEAR of a lead under the capture's window to the window's top) T_FREE in all, its reseats not
        counted, without the thread engaging, the stroke gives up there as stalled, and ``Screwing.run`` sets it down
        again (``Screwing.rewind``, ``rewind_goal``).  A part stuck at the static part's thread start (``at_wall``):
        stalled there, turned on less than STUCK_TURN in STALL_T_NEAR (its holds counted), or pushed OFF_WALL radial
        clearances off the axis for T_OFF_WALL, is set down again where it is (``Screwing.reseat``: lifted, centred
        while it hangs, lowered) at most N_WALL times a stroke, and the stroke goes on from there; stuck once more, the
        stroke gives up as stalled.  The stuck clock stops while the part is set down (the stroke's own reseats too)
        and goes on from where it was: a part that sinks back onto the thread start each time it is lowered into the
        window does not turn on (restarted at each reseat, the clock left bulb 2 at 55 mm, t2, seed 101 at start phase
        90 deg, to be set down 28 times in 150 s, up to 3 times at each place, and it never engaged).  Stuck within
        PLACE of where it was set down before in the stroke, the part is not set down there again: the stroke gives up
        as stalled, and ``Screwing.run`` turns it on into the window from where it sat (``rewind_goal``).  Returns
        whether it stalled."""
        H, dt, S = self.H, self.dt, self.env.start
        lead, near, walls, self.furthest, self.seats = 2 * math.pi * S.L, 0.0, 0, self.psi, []
        sat = None
        try:
            while True:
                gen, stuck, off, yaw0 = super().stroke(), 0.0, 0.0, H.st("yaw")
                try:
                    act = next(gen)
                    while True:
                        got = yield act
                        if H.engaged:
                            stuck, off, yaw0 = 0.0, 0.0, H.st("yaw")
                        elif not self.reseating:
                            e = self.helix_offset()
                            if -RISE_TOL - NEAR * lead <= e <= DROP_TOL:
                                near += dt
                            wall = self.at_wall()
                            if wall and e < -RISE_TOL:
                                sat = (e, H.st("yaw"))
                            if wall and wrap(yaw0 - H.st("yaw")) < STUCK_TURN:
                                stuck += dt
                            else:
                                stuck, yaw0 = 0.0, H.st("yaw")
                            off = off + dt if wall and H.st("radial") > OFF_WALL * S.r_tol else 0.0
                            if near > T_FREE or stuck > STALL_T_NEAR or off > T_OFF_WALL:
                                gen.close()
                                break
                        act = gen.send(got)
                    stalled = True
                except StopIteration as end:
                    stalled = end.value
                if near > T_FREE or not stalled or H.engaged or not self.at_wall():
                    return stalled
                y = H.st("yaw")
                if walls >= N_WALL or any(abs(wrap(y - y0)) < PLACE for y0 in self.seats):
                    if sat is not None and abs(wrap(sat[1] - y)) < PLACE:
                        self.ahead = sat[0] + S.L * wrap(sat[1] - y)
                    return stalled
                walls += 1
                yield from self.reseat()
        finally:
            self.furthest = self.seats = None

    def step(self, gap: float | None = None):
        """As ``Screwing.step``, but in a free part's stroke (``free_stroke``) the yaw command turns back at most
        BACK_MAX from the furthest it has turned on.  A hold there (``Screwing.stroke``) takes the command back to the
        part at once, and the stroke's lead bound takes it back with the part: with the hand 12 deg behind its command
        (the lead bound), the command's step back of 12 deg to the part turned the hand back past it, and the command
        followed the part back at 76 deg/s for 164 deg until the bulb was thrown off the thread start (197 N raw; bulb 3
        at 70 mm, t4, seed 100 at start phase 15 deg).  Bounded, the bulb turned back 30 deg, the stroke found it stuck,
        and it was set down again and engaged (15 N raw at most).  In the 224 other probe runs (seeds 0-2 and 100-114,
        start phases varied) the command turned back 27 deg at most.  A stroke's own step (``stroking``, not a
        reseat's) is gated first (``gate``) and marked for ``track`` (``stroke_step``)."""
        own = self.stroking and not self.reseating
        if own:
            self.gate()
        if self.furthest is not None and not (self.H.engaged or self.reseating):
            self.furthest = min(self.furthest, self.psi)
            self.psi = min(self.psi, self.furthest + BACK_MAX)
        self.psi_cmd, self.z_cmd, self.stroke_step = self.psi, self.z, own
        return (yield from super().step(gap))

    def gate(self) -> None:
        """The force gates of a stroke's own step, before its action (``gated_parts``): from |f_c| at F_GATE_C or
        |f_z| at F_GATE_Z (each on until it is under F_UNGATE) the hand pushes the bulb, and the yaw and height
        commands hold, the admittance's sideways offset goes into the command (it then turns with the hand: left
        world-fixed it turned into the closing axis, seed 112, 55 to 66 N) and the command gives way GIVE_GATE to f_c
        along the closing axis (the stroke's own admittance gives way along the axis).  From F_TURN_STOP the yaw
        command holds too.  A load that lasts ends the stroke as stalled (``Screwing.stroke``)."""
        fc, fz, f = self.gated_parts()
        self.gate_c = abs(fc) >= (F_UNGATE if self.gate_c else F_GATE_C)
        self.gate_z = abs(fz) >= (F_UNGATE if self.gate_z else F_GATE_Z)
        gated = self.gate_c or self.gate_z
        if self.psi_cmd is None or not (gated or float(np.linalg.norm(f)) >= F_TURN_STOP):
            return
        self.psi = max(self.psi, self.psi_cmd)
        self.fire("b" if gated else "stop")
        if gated:
            pil = self.pilot
            self.z = self.z_cmd
            self.delta = self.delta + rot2(-self.psi) @ (pil.bias[:2] + GIVE_GATE * fc * self.closing()[:2])
            pil.bias = np.r_[0.0, 0.0, pil.bias[2]]

    def at_wall(self) -> bool:
        """Whether the free part is at the static part's thread start: its height above the helix in the capture's
        window or up to WALL under it."""
        return -RISE_TOL - WALL <= self.helix_offset() <= DROP_TOL

    def rewind_goal(self, psi0: float, stalled: bool) -> float:
        """As ``Screwing.rewind_goal``, but a part that stalled up to WALL under the capture's window is turned on to
        E_AHEAD as one within NEAR of a lead under it is, not back BACKOFF to the same place, where it stalls again:
        NEAR of a lead is 0.23-0.47 mm (t4 to t2).  A part stuck again where it was set down (``free_stroke``) is
        turned on from where it sat under the window there, not from where it is."""
        L, e = self.env.start.L, self.helix_offset() if self.ahead is None else self.ahead
        self.ahead = None
        on = (E_AHEAD - e) / L
        if stalled and -RISE_TOL - WALL <= e < -RISE_TOL and self.H.j7() + on < J7_REACH:
            return self.psi - on
        return super().rewind_goal(psi0, stalled)

    def reseat(self):
        """As ``Screwing.reseat``, flagged (``reseating``), and in a free part's stroke the part's yaw kept
        (``seats``)."""
        if self.seats is not None:
            self.seats.append(self.H.st("yaw"))
        self.reseating = True
        try:
            yield from super().reseat()
        finally:
            self.reseating = False

    def lower(self):
        """As ``Screwing.lower``, but a free part that hangs tilted more than the capture allows (TILT_TOL) with the
        hand's roll at LEAN_MAX (``Screwing.reseat`` lowers it from where it hangs in the pinch, centred) is cocked in
        the pinch: it hangs on first, the roll taken on past LEAN_MAX (``uncocking``, ``unroll``) until it hangs within
        TILT_GO (coaxial enough to turn, ``Screwing.settle``), at most T_RESEAT.  Bulb 2 at 55 mm is pinched at its
        equator, its centre of mass 2.2-4.5 mm above the pinch line.  Tipped across the closing axis by its first
        contact on the thread start's crest (t2, seed 101, start phase 90 deg), it stayed cocked with the roll at
        LEAN_MAX and hung 1.26-1.29 deg tilted after each of 8 reseats; it never engaged.  Hung on, it stood to
        0.48 deg in 0.95 s and engaged at 36.5 s.  Let go where it sat to be gripped again, it toppled (1.2 to 11.4 deg
        and 9.8 mm off the axis 0.3 s after the pads opened, and to 102 deg at the second try)."""
        H = self.H
        if H.st("tilt") > TILT_TOL and abs(self.roll) >= LEAN_MAX and not H.engaged:
            self.uncocking, t = True, 0.0
            try:
                while t < T_RESEAT and H.st("tilt") > TILT_GO:
                    t += self.dt
                    yield from self.step()
            finally:
                self.uncocking = False
        yield from super().lower()

    def unroll(self) -> None:
        """While a cocked free part hangs (``lower``): its lean across the closing axis past LEAN_DEAD, the way the
        roll has run to LEAN_MAX, into ``extra`` as ``Screwing.track`` takes it into the roll (KL a step, at most
        LEAN_STEP), the roll and ``extra`` together at most ROLL_HANG."""
        e = float(self.part_lean() @ np.cross(Z, self.closing()))
        if abs(e) > LEAN_DEAD and e * self.roll > 0.0:
            d = float(np.clip(KL * (e - math.copysign(LEAN_DEAD, e)), -LEAN_STEP, LEAN_STEP))
            self.extra = float(np.clip(self.extra + d, -(ROLL_HANG - LEAN_MAX), ROLL_HANG - LEAN_MAX))

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """As ``Screwing.axes``, the roll ``extra`` added to ``roll``."""
        if not self.extra:
            return super().axes()
        lean, roll = self.lean0 + self.lean, self.roll + self.extra
        c, s, k = self.closing(), math.sin(lean), math.cos(lean)
        a, c = -Z * k - c * s, c * k - Z * s
        return a * math.cos(roll) + np.cross(c, a) * math.sin(roll), c

    def rebase(self) -> None:
        """Take the grasp point's sideways tracking error into the command, the trim the difference, so that the hand
        stays where it is and the command's offset from the thread axis (``delta``) is the grasp point's own.  The
        command turns the grasp point about the thread axis at ``delta``; a free part's trim centres the part, not the
        grasp point (``Screwing.track``), so the grasp point's error is that offset's, and a turn of a carries the part
        up to about 2 sin(a / 2) times it off the axis.  On 12 free turns of 23-299 deg (bulbs 1-3 at t2, dev starts),
        the error 3.3-11.6 mm, the part was carried 2.1-7.3 mm off the axis (0.5-1.05 times that), and sat down
        tilted: bulb 1 at 55 mm (seed 0, start phase 120 deg) from 0.5 to 1.4 deg, hanging 2.8 deg 18 s later, and it
        was not done in the 150 s.  Rebased, the part stayed within 0.3-0.8 mm of the axis on 7 such turns, and
        within 1.7 mm on a 298 deg one (2.1 mm before)."""
        self.fold()
        e = (self.H.grasp() - self.target())[:2]
        self.delta = self.delta + rot2(-self.psi) @ e
        self.pilot.trim = self.pilot.trim - np.r_[e, 0.0]

    def rewind(self, goal: float):
        """As ``Screwing.rewind``, but with the grasp point's sideways tracking error past LAG_STOP (``Screwing.pace``)
        the command is rebased before the turn (``rebase``), and a part whose axis is more than OFF_WALL radial
        clearances off as it starts is centred first while it hangs (as ``Screwing.reseat`` centres it: within
        RADIAL_GO / 2 for T_SEATED, at most T_RESEAT): turned from 0.63-1.35 mm off, parts were carried 2.6-7.3 mm off
        (7 of the 12 turns in ``rebase``).  Centred and rebased, parts that started 0.70-0.98 mm off turned within
        0.3-0.5 mm of the axis (3 turns: bulb 2 at 55 mm and bulb 3 at 80 mm, t2)."""
        H, dt = self.H, self.dt
        off = H.st("radial") > OFF_WALL * self.env.start.r_tol
        if not off and float(np.linalg.norm(self.lag()[:2])) <= LAG_STOP:
            yield from super().rewind(goal)
            return
        self.fold()
        z0, n = self.z, max(1, int(T_OPEN / dt))
        for k in range(n):
            self.z = z0 + REWIND_LIFT * smooth((k + 1) / n)
            yield from self.step()
        t, ok = 0.0, 0.0
        while off and t < T_RESEAT and ok < T_SEATED:
            t += dt
            yield from self.step()
            ok = ok + dt if H.st("radial") < 0.5 * RADIAL_GO else 0.0
        self.rebase()
        yield from self.turn_to(goal, low=J7_LOW, rate=REWIND_RATE)
        yield from self.settle()

    def turn_to(self, goal: float, gap: float | None = None, low: float = J7_SAFE, rate: float = SWING_RATE):
        """As ``Screwing.turn_to``, but the tilted hand's swing back open (``regrasp``) brings it in along its approach
        axis over its last T_COME, to where it backed off from, guarded as the come-in after it, which then has nothing
        left to do (``glide``): the bulb is round, so turned about its axis the pads keep their clearance, and the
        regrasp is T_COME shorter.  A swing back shorter than T_COME (at ``rate``) is slowed to it (``slowed``): after
        a stroke that stalled about 13 deg on, a swing back of 11.5 deg brought the hand in REGRASP_OFF in five steps
        (240 mm/s), the arm fell 29 mm behind, and the right pad met the bulb with 136 N raw (76 N at 10 ms; bulb 3 at
        80 mm, t3, a held-out seed); with the first stroke stopped 15 deg on by a test hook, 62-131 N raw, and slowed,
        no touch (t2 seed 1, t3 seed 0)."""
        if not self.lean0 or gap is None or self.period:
            yield from super().turn_to(goal, gap, low, rate)
            return
        (d0, z0), (d1, z1) = (self.delta.copy(), self.z), self.along(self.delta, self.z, -BACK_OFF)
        start, back = self.psi, goal - self.psi
        n, m = max(1, int(abs(back) / rate / self.dt)), int(T_COME / self.dt)
        self.slowed = n < m
        n = max(n, m)
        for k in range(n):
            if back > 0 and self.H.j7() <= -low:
                break
            self.psi = start + back * smooth((k + 1) / n)
            self.sliding = k >= n - m
            if self.sliding:
                s = smooth((k + m - n + 1) / m)
                self.delta, self.z = d0 + s * (d1 - d0), z0 + s * (z1 - z0)
            yield from self.step(gap)
            if self.sliding:
                self.pilot.give(list(SIDE))
        self.sliding = False

    def glide(self, delta: np.ndarray, z: float, gap: float, t: float, guard: bool = False):
        """As ``Screwing.glide``, but the tilted hand's guarded come-in (``regrasp``) goes only the rest of the way the
        swing back left (``turn_to``), over that share of ``t``, sliding (``track``); and after an unload
        (``guard_off``) the open hand's other moves are guarded (``guarded_glide``)."""
        if self.guard_off and not guard:
            yield from self.guarded_glide(delta, z, gap, t)
            return
        if not (self.lean0 and guard):
            yield from super().glide(delta, z, gap, t, guard)
            return
        left = math.hypot(float(np.linalg.norm(np.asarray(delta) - self.delta)), z - self.z) / REGRASP_OFF
        self.sliding = True
        yield from super().glide(delta, z, gap, max(self.dt, t * min(1.0, left)), guard)
        self.sliding = False

    def guarded_glide(self, delta: np.ndarray, z: float, gap: float, t: float):
        """``Screwing.glide``, but while the 10 ms force (``force``) is at F_GUARD the move pauses, and its start, its
        end and the command give way along the force (GIVE_GATE sideways, GIVE_Z along the axis), T_GUARD in all at
        most."""
        d0, z0, n = self.delta.copy(), self.z, max(1, int(t / self.dt))
        d1, z1, k, paused = np.array(delta, float), float(z), 0, 0.0
        while k < n:
            f = self.force()
            if float(np.linalg.norm(f)) >= F_GUARD and paused < T_GUARD:
                paused += self.dt
                off, dz = rot2(-self.psi) @ (GIVE_GATE * f[:2]), GIVE_Z * float(f[2])
                d0, d1, z0, z1 = d0 + off, d1 + off, z0 + dz, z1 + dz
                self.delta, self.z = self.delta + off, self.z + dz
                self.fire("guard")
            else:
                k += 1
                s = smooth(k / n)
                self.delta, self.z = d0 + s * (d1 - d0), z0 + s * (z1 - z0)
            yield from self.step(gap)

    def back_off(self, d: float, gap: float, t: float = T_BACK):
        """As ``Screwing.back_off``, sliding (``track``), and at the release (RETREAT) over T_LEAVE.  Opened where it
        is (``open_hand``), over T_OUT it kept 1.2-1.3 mm off the bulb on both sides with its tracking error under
        0.1 mm (measured)."""
        self.sliding = bool(self.lean0)
        yield from super().back_off(d, gap, T_LEAVE if self.lean0 and d == RETREAT else t)
        self.sliding = False

    def regrasp(self, psi0: float, squeeze: float):
        """As ``Screwing.regrasp`` (a bulb has no flats: the swing back goes to ``psi0``), but the tilted hand's
        height reset back to the first grasp's height, if over DZ_SAFE, goes at RESET_RATE on average, sliding
        (``track``) and giving sideways to the pads' touch as the come-in does, and then, as after a swing back slowed
        to T_COME (``turn_to``), the pads close once the grasp point is within LAG_CLOSE of its target (T_CATCH at
        most).  Along the tilted closing axis a mm of height takes 0.23-0.43 mm from one pad's clearance (1.2-1.4 mm)
        and gives it to the other's, so a reset of 3-5 mm or more meets the bulb however slow: over T_SETTLE, as
        _threads does it, the right pad hit it at 93-99 N raw (82 N at 10 ms) with the grasp point 7.1 mm behind
        (bulb 3 at 80 mm, t3, a held-out seed, after a pinch made with the arm 10-24 mm off); with the first reset set
        9 mm low by a test hook, at 21-34 N raw over T_SETTLE and at 10-13 N at RESET_RATE (t2 seed 1, t3 seed 0)."""
        if not self.lean0:
            return (yield from super().regrasp(psi0, squeeze))
        g_open = yield from self.open_hand(0.0)
        self.fold()
        yield from self.centre(g_open)
        home = self.delta.copy(), self.z
        yield from self.back_off(BACK_OFF, g_open)
        reset = bool(self.lean or self.roll)
        self.lean = self.roll = 0.0
        if reset:                              # onto the approach line through ``home`` at the reset tilt
            yield from self.glide(*self.along(*home, BACK_OFF), g_open, T_SETTLE)
        yield from self.turn_to(psi0, g_open)
        yield from self.glide(*home, g_open, 2 * T_BACK, guard=True)
        self.fold()
        dz = float(np.asarray(self.H.st("part_pos"), float)[2]) + self.grip_z - float(self.H.grasp()[2])
        large = abs(dz) > DZ_SAFE
        z0, n = self.z, max(1, int((max(T_SETTLE, abs(dz) / RESET_RATE) if large else T_SETTLE) / self.dt))
        self.sliding = large
        for k in range(n):
            self.z = z0 + dz * smooth((k + 1) / n)
            yield from self.step(g_open)
            if large:
                self.pilot.give(list(SIDE))
        self.sliding = False
        t = 0.0
        while (large or self.slowed) and t < T_CATCH and float(np.linalg.norm(self.lag())) > LAG_CLOSE:
            t += self.dt
            yield from self.step(g_open)
            self.pilot.give(list(SIDE))
        yield from self.close(g_open, squeeze)

    def release(self):
        """As ``Screwing.release``, but after an unload (``open_hand``) the upright hand's rise is guarded
        (``glide``), as the tilted hand's centring and back-off are."""
        g_open = yield from self.open_hand(T_HOLD)
        self.fold()
        for _ in range(int(0.3 / self.dt)):
            yield from self.step(g_open)
        if self.lean0:
            yield from self.centre(g_open)
            yield from self.back_off(RETREAT, g_open, T_OUT)
        elif self.guard_off:
            yield from self.glide(self.delta, self.z + RETREAT, g_open, T_RISE)
        else:
            z0, n = self.z, max(1, int(T_RISE / self.dt))
            for k in range(n):
                self.z = z0 + RETREAT * smooth((k + 1) / n)
                yield from self.step(g_open)
        for _ in range(int(T_STILL / self.dt)):
            yield from self.step(g_open)


def policy(env, pilot: Pilot):
    if not env.pinch_fits:
        yield from no_pinch(env, pilot)
        return
    yield from Bulb(env, pilot, tightened).run()


def arm_for(argv) -> dict | None:
    """The arm controller's settings for the variant named by the command line's tokens: NO_PINCH_ARM for a bulb no
    pinch fits, make_env's own for the others."""
    from dexsuite.environments.single.contactbench.threads import BULB_NO_PINCH, InstallLightBulb

    toks, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a.startswith("-"):
            skip = "=" not in a
        else:
            toks.append(a)
    chosen = InstallLightBulb.resolve_variant("-".join(toks))
    return NO_PINCH_ARM if chosen["Lightbulb geometry"] in BULB_NO_PINCH else None


if __name__ == "__main__":
    raise SystemExit(run("cb_install_light_bulb", policy, __doc__, arm=arm_for(sys.argv[1:])))
