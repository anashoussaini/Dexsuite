"""Shared parts of the thread-task experts (``cb_put_bottle_cap_onto_bottle``, ``cb_install_light_bulb``,
``cb_thread_nut_onto_screw``): the part starts pinched above its thread, and the hand screws it on in regrasp
strokes.

ContactBench's in-hand thread expert (appendix_tasks/_kit_thread.py, screw_nut_onto_screw.py): centre the part on the
thread axis, lower it onto the thread start with a light press, twist in wrist strokes (grip, turn the wrist, open,
turn back, regrip) until the thread is engaged and the part is down on its seat, tighten it, open, rise 70 mm and keep
still for the holding probe.  The nut is turned on until the whole nut is on the bolt's full thread instead.

Every command is closed on measured state: the part's axis offset from the thread axis and its tilt (the hand centres
it and stands it upright: along the closing axis by tilting, across it by moving over its base and, past 0.3 deg, by
rolling about the closing axis, where the pads' torsional friction holds the part), its height above the seat (the
hand follows the helix down) and above the helix at its yaw (the stroke slows near the thread start), whether the
thread has engaged, its seat and preload, the hand's grasp point (from the wrist's pose) and yaw, joint 7, the pads'
forces and the contact force on the gripper.  The part is not let go before its thread has engaged: on the thread
start it rests on the static part's thread pieces, and let go there it slid off (a bulb within 0.3 s).  The first
stroke from the start turns it about a full turn, so the thread starts meet at any phase; a stroke that runs out of
wrist range lifts the part 1.5 mm and turns it back in the hand, and one that stalls just short of the capture's
window lifts it and turns it on into the window.  While the hand is open between later strokes the part is held by
thread friction alone (the kit's friction is self-locking: an engaged part does not back-drive).

The hand turns about the part's axis (the grasp point keeps its offset from the axis in the hand's frame), mostly
with the Franka's joint 7, clockwise seen from above as joint 7 rises.  The IK also swings the shoulder and the elbow
(its posture task pulls toward the start pose) and then settles millimetres off its target, so the measured grasp
point's error is integrated into the target every step, and a stroke slows down while the error grows: the pinch
holds about 1 mm of error (the pads squeeze about 1.2 mm into the part).

Bulb 3's 80 mm reflector is pinched with the hand tilted 15 deg (the task's ``grip_lean``): its rim is 76.9 mm across
along the tilted closing axis and the pads open 1.3 mm a side around it, so between strokes the open hand centres
itself on the bulb, backs off 50 mm along its approach axis to turn back, and comes in again guarded along the same
line; it leaves the same way, over 4 s.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from dexsuite.environments.single.contactbench.threads import DROP_TOL, RISE_TOL
from scripts.contactbench.experts._common import Episode, Pilot, make_env, np1, quat_to_mat, smooth

DEG = math.pi / 180
G = 9.81
Z = np.array([0.0, 0.0, 1.0])
J7_SAFE = 145.0 * DEG          # joint 7 kept inside this once the part is on the thread (limit 166 deg; measured:
                               # one free-space stroke from the start, joint 7 at -160 deg, at 40 deg/s held the grasp
                               # point within 0.34 mm to joint 7 at 157 deg and turned the hand 362 deg)
J7_REACH = 155.0 * DEG         # ... and inside this while the part is still free: it is not let go before its thread
                               # has engaged (released on the thread start, a part slides off it), so the first stroke
                               # turns it about a full turn, past the thread start at any phase
J7_LOW = 161.0 * DEG           # turning a free part back to its stroke's start, joint 7 kept above -this
STROKE = 300.0 * DEG           # rad, the hand's turn per stroke at most
TURN_RATE = 40.0 * DEG         # rad/s, the stroke's rate at most (ContactBench: 1.2 rad/s; at 60 deg/s the IK's
                               # error at the grasp point reached 6 mm in the first stroke); slower while it grows
SEAT_RATE = 15.0 * DEG         # rad/s once seated (ContactBench OMEGA_SEAT 0.25 rad/s)
TURN_RAMP = 0.3                # s, the stroke's rate ramps up from rest over this
SWING_RATE = 45.0 * DEG        # rad/s, mean rate turning back with the hand open (smoothstep, peak 68 deg/s; at a
                               # mean 60 deg/s the IK lost the grasp point by 39 mm)
LAG_MAX = 12.0 * DEG           # the yaw command leads the measured part by at most this
KI = 0.5                       # per control step: the grasp point's tracking error integrated into the target
KI_PART = 0.1                  # per control step: the free part's axis offset from the thread axis, the same way
KL = 0.2                       # per control step: the free part's lean, into the hand's tilt: along the closing
                               # axis, about the axis across it (``lean``); across it, past LEAN_DEAD, about the
                               # closing axis (``roll``).  The pinch holds the part rigidly both ways, about the
                               # closing axis by the pads' torsional friction (the task's PadTorsion).  Without the
                               # roll, bulb 2 at 55 mm (t2, seed 101), pinched on its globe, leaned 1.2-1.7 deg across
                               # the closing axis from its first stroke on, past ALIGN_TILT, and its thread never
                               # engaged; with it, the lean stayed under 0.3 deg and the thread engaged at 27 s
LEAN_DEAD = 0.3 * DEG          # rad, the lean across the closing axis the roll leaves alone (half ALIGN_TILT)
LEAN_STEP = 0.05 * DEG         # rad per control step, the tilt's change at most (1 deg/s)
LEAN_MAX = 3.0 * DEG           # rad, the tilt at most
TRIM_STEP = 0.00025            # m per control step, the integrated correction's change at most (5 mm/s; the IK's
                               # error changes by up to 1-2 mm/s)
TRIM_STEP_PART = 0.00005       # m per control step (1 mm/s) while the free part is centred: a part pinched on a
                               # round section (the bulbs' globes) swings in the pinch like a pendulum (period about
                               # 0.6 s), and a 0.9 mm step of the hand set it swinging by 15 deg
TRIM_MAX = 0.025               # m, the integrated correction at most (the IK's error reaches 15-18 mm far from the
                               # start pose)
F_LIGHT = 3.0                  # N on the gripper: a light contact (the pinch while turning: 0.2-3 N)
F_FREEZE = 8.0                 # N: a firm contact, not the IK, holds the hand off its target: the correction stops
F_BLEED = 12.0                 # N: a hard contact: the correction returns to its value at the last light contact
BLEED = 0.1                    # per control step
LAG_SLOW, LAG_STOP, PACE_MIN = 0.0004, 0.0010, 0.2   # m: the stroke slows as the grasp point's tracking error grows
                                                     # from LAG_SLOW to LAG_STOP, to PACE_MIN of its rate
SQUEEZE_N = 6.0                # N per pad while turning (ContactBench's admittance band: 5-9 N)
SQUEEZE_SEAT_N = 10.0          # N per pad while tightening (ContactBench: 8-12 N once seated)
                               # (the squeeze is the finger drive's offset from the measured gap, set every step: the
                               # UMI's pads are soft, so a fixed gap command loses most of its force as they give)
OPEN = 0.005                   # m per side the pads open between strokes (ContactBench: touch + 6 mm)
CLOSE_SPEED = 0.02             # m/s of gap, closing onto the part (the pads meet it at 10 mm/s)
F_TOUCH = 0.3                  # N above the part's weight on the hand: the part sits on the thread start
F_PRESS = 0.5                  # N, the light press while the thread is found (ContactBench F_PRESS 1.5 N; the pads
                               # creep down the part under a steady axial load, 0.2 mm/s at 1 N); none once the
                               # thread has engaged: the helix carries the part down (ContactBench F_AX_PRESS 0.5 N)
GIVE_Z = 2e-5                  # m/N per step, the admittance along the axis
GIVE_C = 3e-5                  # m/N per step along the closing axis (the pinch's two pads: about 10 N/mm)
DESCENT = 0.004                # m/s, lowering onto the thread start
SEAT_DESCENT = 0.002           # m/s while settling there, whenever the part is not pressing on it
T_SEAT, T_SEATED = 6.0, 0.3    # s: settling ends once the part has sat coaxial and still this long, or after T_SEAT
TILT_GO, RADIAL_GO = 0.5 * DEG, 0.0002   # coaxial enough to start turning (rad, m)
SINK_RATE = 0.0002             # m/s: the part has stopped sinking onto the thread start
T_OFF = 1.0                    # s sitting with its axis more than RADIAL_GO off: the part is set down again
RESEAT_LIFT = 0.001            # m: lifted this far off the thread start, the part hangs in the pinch to be centred
T_RESEAT = 3.0                 # s at most centring it there
NEAR = 0.1                     # of the lead: the part's height above the helix at its yaw this close below the thread
                               # start's window (the capture's -0.45 .. +0.3 mm), the stroke turns at START_RATE ...
START_RATE = 10.0 * DEG        # rad/s (the capture needs 0.05 rad/s the engaging way)
ALIGN_RADIAL, ALIGN_TILT = 0.8, 0.6 * DEG   # ... and holds while the axis is off by more than this x the thread's
                                            # radial clearance or tilted more than this (the capture's: 1 x, 0.75 deg)
T_WAIT = 2.0                   # s held there in all, not turning on, before the part is set down again ...
MAX_RESEATS = 2                # ... at most this often in a stroke; then it turns on at START_RATE without holding
REWIND_LIFT = 0.0015           # m, the free part's lift off the thread start before it is turned back in the hand
REWIND_RATE = 20.0 * DEG       # rad/s, mean rate turning it back (smoothstep): a part pinched on a round section
                               # swings about the pinch line (measured, the bulbs at 45 deg/s: 5-13 deg, 6-10 mm off)
BACKOFF = 45.0 * DEG           # a stroke stalled on the thread start turns the part back this far (at most to its
                               # start) and tries again ...
E_AHEAD = -0.0002              # m: ... but one stalled within NEAR of a lead below the capture's window turns it on,
                               # lifted, to where it is this high above the helix (``helix_offset``; the window:
                               # -0.45 .. +0.30 mm), and sets it down there.  Bulb 3 at 80 mm (t2, seed 102) rested
                               # 0.65-0.72 mm under the helix, 15-20 deg short of the window; turned on along the
                               # thread start it was pushed 1-8 mm off the axis every time, and turned back it stalled
                               # at the same place again
MAX_REWINDS = 4
PRELOAD = 5.0                  # N, tightened (ContactBench PRELOAD_TIGHT)
RETREAT = 0.070                # m, the rise after the release (ContactBench RETREAT)
BACK_OFF, T_BACK = 0.050, 1.0  # m, s: a tilted hand (the task's ``grip_lean``) backs off this far along its approach
                               # axis to turn back open, and comes in again guarded over 2 T_BACK: around bulb 3's
                               # 80 mm rim its pads open 1.3 mm a side, and turned back there a pad caught the rim
                               # (17.6 N) and turned the bulb back up its thread (measured, 10 deg tilt)
T_OUT = 4.0                    # s, a tilted hand's back-off at the release (RETREAT).  Over T_RISE it ran up to 1.3 mm
                               # off its approach axis, and its lower pad, which passes the rim on the way out, hit
                               # the seated bulb (38 N; bulb 3 at 80 mm, t2 and t2p5, seed 101).  Over 4 s, not yet
                               # centred (``centre``), it kept 0.15 mm or more off it
SIDE = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))    # the hand gives sideways (``close``)
T_ALIGN, T_OPEN, T_CLOSE, T_RISE = 0.8, 0.3, 0.4, 1.2
T_HOLD = 0.4                   # s held at the end, squeezing, before the pads open (ContactBench: tight hold 0.4 s)
T_SETTLE = 0.3                 # s the open hand waits at the stroke's start before it closes
T_STILL = 6.0                  # s kept still after the rise (the probe runs 0.4 s after the hand stops, 2 s long)
MAX_STROKES = 16               # ContactBench's stroke budget
STALL_T, STALL_DEG = 1.5, 1.0  # a stroke that turns the part less than STALL_DEG in STALL_T s (not holding) has stalled
STALL_T_NEAR = 3.0             # s, the same near the thread start (NEAR): a free part climbing onto the thread there
                               # creeps at 0.7-1 deg/s (measured, bulb 1 at 55 mm, seed 2: with STALL_T its first stroke
                               # stalled 0.3 mm short of the capture's window, was turned back and never caught)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class Hand:
    """The hand pointing down, turned about the vertical (measured), and the task's part state."""

    def __init__(self, env, pilot: Pilot):
        self.env, self.pilot = env, pilot

    def yaw(self, near: float = 0.0) -> float:
        """The closing axis's yaw (rad), unwrapped near ``near``."""
        left, right = self.pilot._pads()
        return near + wrap(math.atan2(right[1] - left[1], right[0] - left[0]) - near)

    def j7(self) -> float:
        return float(np1(self.env.robot.arm_ent.get_dofs_position())[6])

    def quat(self, psi: float) -> np.ndarray:
        return self.pilot.quat_for(-Z, [math.cos(psi), math.sin(psi), 0.0])

    def grasp(self) -> np.ndarray:
        """The grasp point fixed in the hand (where the pads meet with the fingers centred), from the wrist's pose:
        unlike the pads' midpoint it moves off the part when the fingers give along the closing axis."""
        p, q = self.pilot._wrist()
        return p + quat_to_mat(q) @ self.pilot.grasp_w

    def st(self, key: str):
        v = self.env.start.st[key]
        return v[0] if np.ndim(v) else v

    @property
    def engaged(self) -> bool:
        return bool(self.env.start.engaged[0])

    @property
    def seated(self) -> bool:
        return bool(self.env.seated()[0])

    @property
    def preload(self) -> float:
        return float(self.env.preload()[0])


class Screwing:
    """Screw the held part onto its thread until ``done(hand)`` holds, then release, rise and keep still.

    The grasp target is the rotation centre ``ctr`` (the thread axis) plus the grasp point's offset ``delta`` from it
    in the hand's frame, turned to the yaw command ``psi``, at height ``z``."""

    def __init__(self, env, pilot: Pilot, done):
        self.env, self.pilot, self.done = env, pilot, done
        self.H = H = Hand(env, pilot)
        self.dt = env.control_dt
        # Pilot.calibrate reads the pad thickness from the pads' bounding boxes, which is right only with the closing
        # axis along a world axis; the task measures it from the pads' collision vertices at any yaw
        pilot.pad_t = env.pad_t
        pilot.max_gap = 2 * pilot.q_max + pilot.q_c - pilot.pad_t
        self.weight = env.geo.mass * G
        self.thread = np.asarray(env.start.axis_p[0], float)[:2]
        self.period = 2 * math.pi / env.FLATS if env.FLATS else 0.0
        self.psi = H.yaw()
        gp = pilot.grasp_now()
        self.z = float(gp[2])
        self.grip_z = float(gp[2] - np.asarray(H.st("part_pos"), float)[2])   # the grasp's height on the part
        self.ctr = self.part_axis()            # the first target is where the hand is (approach() then centres it)
        self.delta = rot2(-self.psi) @ (gp[:2] - self.ctr)
        self.f_sq = SQUEEZE_N
        self.gap = pilot.squeeze_gap(self.f_sq, pilot.gap_now())
        self.trim_ok = pilot.trim.copy()
        self.aligning = False
        self.supported = False
        self.lean = 0.0                        # rad: the hand's tilt about the axis across its closing axis ...
        self.lean0 = float(getattr(env, "grip_lean", 0.0))   # ... on top of the start pinch's (bulb 3 at 80 mm)
        self.roll = 0.0                        # rad: the hand's roll about its closing axis

    # ── measured ──
    def part_axis(self) -> np.ndarray:
        """The part's axis (xy): the thread axis plus its measured offset."""
        return self.thread + np.asarray(self.H.st("offset"), float)[:2]

    def target(self) -> np.ndarray:
        return np.r_[self.ctr + rot2(self.psi) @ self.delta, self.z]

    def lag(self) -> np.ndarray:
        """The hand's grasp point less the grasp target (m, world)."""
        return self.H.grasp() - (self.pilot.last_p + self.pilot.bias)

    def closing(self) -> np.ndarray:
        return np.array([math.cos(self.psi), math.sin(self.psi), 0.0])

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """The hand's approach and closing axes: pointing down, the closing axis at the yaw ``psi``, tilted
        ``lean0 + lean`` about the axis across it, then rolled ``roll`` about the closing axis."""
        lean = self.lean0 + self.lean
        c, s, k = self.closing(), math.sin(lean), math.cos(lean)
        a, c = -Z * k - c * s, c * k - Z * s
        return a * math.cos(self.roll) + np.cross(c, a) * math.sin(self.roll), c

    def quat(self) -> np.ndarray:
        """The hand's orientation along ``axes`` (about the grasp point: the pads stay where they are)."""
        return self.pilot.quat_for(*self.axes())

    def press(self) -> float:
        """The part's push up on the hand (N): above F_TOUCH it sits on the thread start."""
        return float(self.pilot.hand_force() @ Z) + self.weight

    def axis_error(self) -> np.ndarray:
        """The free part's axis off the thread axis (m, xy): at its thread start while it hangs in the pinch, at the
        grasp point's height while it sits on the thread start.  A part pinched on a round section (a bulb's globe)
        pivots about the pinch line, and sitting, its base is held by friction: moving the hand then tilts it, so the
        hand stands it upright over its base instead (its base is centred while it hangs)."""
        H = self.H
        off = np.asarray(H.st("offset"), float)[:2]
        if not self.supported:
            return off
        R = quat_to_mat(np.asarray(H.st("part_quat"), float))
        a = np.asarray(H.st("part_pos"), float) + R @ self.env.start.a
        return off + R[:2, 2] / R[2, 2] * (H.grasp()[2] - a[2])

    def helix_offset(self) -> float:
        """The free part's height above the helix at its yaw, on the nearest turn (m; the kit's lead, the part's lift
        and yaw measured): its thread start meets the static part's where this is about 0."""
        L, z, yaw = self.env.start.L, self.H.st("lift"), self.H.st("yaw")
        return z - L * (yaw + 2 * math.pi * round((z / L - yaw) / (2 * math.pi)))

    def part_lean(self) -> np.ndarray:
        """The free part's axis less the thread axis's direction (world, rad for small angles)."""
        S = self.env.start
        return S.RW[0] @ S.st["rel"]["R"][0][:, 2] - S.axis_d[0]

    def coaxial(self) -> bool:
        H = self.H
        return H.st("radial") <= ALIGN_RADIAL * self.env.start.r_tol and H.st("tilt") <= ALIGN_TILT

    # ── one control step ──
    def step(self, gap: float | None = None):
        """The action for the current command, then the tracking error integrated into the pilot's trim.  Without a
        ``gap`` the pads squeeze the part with ``f_sq`` N each: the gap command is set inside the measured gap every
        step."""
        yield self.pilot.action(self.target(), self.quat(), self.gap if gap is None else gap)
        self.track()
        if gap is None:
            self.gap = self.pilot.squeeze_gap(self.f_sq, self.pilot.gap_now())

    def track(self) -> None:
        """The arm's tracking error integrated into the pilot's trim: the hand's grasp point onto its target, and
        while the free part is in the pinch, its axis onto the thread axis instead (``axis_error``), by at most
        TRIM_STEP a step (TRIM_STEP_PART for the part).  With the part in the pinch the height is the axial
        admittance's (a part on the thread start holds the hand up: its lag is not the IK's).  Under a firm contact
        the trim stops; under a hard one it returns to its value at the last light contact (the contact, not the IK,
        holds the hand off its target).  The free part's lean goes into the hand's tilt, KL a step, by at most
        LEAN_STEP: along the closing axis into ``lean``, across it (past LEAN_DEAD) into ``roll``."""
        pil, H = self.pilot, self.H
        f = float(np.linalg.norm(pil.hand_force()))
        self.supported = self.press() > F_TOUCH
        pinched = min(pil.pad_forces()) > 0.5
        if pinched and not H.engaged:
            lean, c = self.part_lean(), self.closing()
            d = float(np.clip(KL * float(lean @ c), -LEAN_STEP, LEAN_STEP))
            self.lean = float(np.clip(self.lean - d, -LEAN_MAX, LEAN_MAX))
            e = float(lean @ np.cross(Z, c))
            if abs(e) > LEAN_DEAD:
                d = float(np.clip(KL * (e - math.copysign(LEAN_DEAD, e)), -LEAN_STEP, LEAN_STEP))
                self.roll = float(np.clip(self.roll + d, -LEAN_MAX, LEAN_MAX))
        if f < F_LIGHT:
            self.trim_ok = pil.trim.copy()
        if f >= F_BLEED:
            pil.trim = pil.trim + BLEED * (self.trim_ok - pil.trim)
            return
        if f >= F_FREEZE:
            return
        e, cap = KI * self.lag(), TRIM_STEP
        if pinched:
            e[2] = 0.0
            if not H.engaged:
                e[:2] = 0.0 if self.aligning else KI_PART * self.axis_error()
                cap = TRIM_STEP_PART
        n = float(np.linalg.norm(e))
        if n > cap:
            e *= cap / n
        pil.trim = pil.trim - e
        n = float(np.linalg.norm(pil.trim))
        if n > TRIM_MAX:
            pil.trim *= TRIM_MAX / n

    def fold(self) -> None:
        """Take the admittance's offset into the command: sideways into ``delta`` (it then turns with the hand),
        along the axis into ``z``."""
        p = self.target()[:2] + self.pilot.bias[:2]
        self.delta = rot2(-self.psi) @ (p - self.ctr)
        self.z += float(self.pilot.bias[2])
        self.pilot.bias = np.zeros(3)

    def pace(self) -> float:
        """The stroke's rate factor: 1 with the grasp point's sideways tracking error under LAG_SLOW, PACE_MIN past
        LAG_STOP (along the axis the hand follows the admittance or the helix, not the IK)."""
        lag = float(np.linalg.norm(self.lag()[:2]))
        return min(1.0, max(PACE_MIN, (LAG_STOP - lag) / (LAG_STOP - LAG_SLOW)))

    # ── phases ──
    def approach(self):
        """Carry the part's axis onto the thread axis (smoothstep over T_ALIGN from where it is), lower it onto the
        thread start and let it settle there."""
        c0, n = self.ctr.copy(), int(T_ALIGN / self.dt)
        self.aligning = True
        for k in range(n):
            self.ctr = c0 + (self.thread - c0) * smooth((k + 1) / n)
            yield from self.step()
        self.aligning = False
        for _ in range(int(3.0 / self.dt)):
            if float(self.pilot.hand_force() @ Z) + self.weight > F_TOUCH:
                break
            self.z -= DESCENT * self.dt
            yield from self.step()
        yield from self.settle()

    def settle(self):
        """Press the free part lightly onto the thread start without turning it, lowering the hand whenever the part
        is not pressing on it (SEAT_DESCENT), until it has sat coaxial (TILT_GO, RADIAL_GO) and stopped sinking for
        T_SEATED, at most T_SEAT.  A part sitting with its axis more than RADIAL_GO off for T_OFF is set down again
        (``reseat``)."""
        H, pil, dt = self.H, self.pilot, self.dt
        t, held, off, lift_prev = 0.0, 0.0, 0.0, H.st("lift")
        while t < T_SEAT and held < T_SEATED:
            t += dt
            press = self.press()
            if press < F_TOUCH:
                self.z -= SEAT_DESCENT * dt
            yield from self.step()
            pil.give([Z], ref=[F_PRESS - self.weight], gain=[GIVE_Z])
            off = off + dt if press > F_TOUCH and H.st("radial") > RADIAL_GO else 0.0
            if off > T_OFF:
                yield from self.reseat()
                off = 0.0
            lift = H.st("lift")
            coaxial = H.st("tilt") < TILT_GO and H.st("radial") < RADIAL_GO
            held = held + dt if coaxial and press > F_TOUCH and (lift_prev - lift) / dt < SINK_RATE else 0.0
            lift_prev = lift

    def reseat(self):
        """Lift the free part RESEAT_LIFT off the thread start, still pinched, centre its axis while it hangs (within
        RADIAL_GO / 2 for T_SEATED, at most T_RESEAT), and lower it until it sits again."""
        dt = self.dt
        self.fold()
        z0, n = self.z, max(1, int(T_OPEN / dt))
        for k in range(n):
            self.z = z0 + RESEAT_LIFT * smooth((k + 1) / n)
            yield from self.step()
        t, ok = 0.0, 0.0
        while t < T_RESEAT and ok < T_SEATED:
            t += dt
            yield from self.step()
            ok = ok + dt if self.H.st("radial") < 0.5 * RADIAL_GO else 0.0
        yield from self.lower()

    def lower(self):
        """Lower the free part at SEAT_DESCENT until it sits on the thread start (at most 3 s)."""
        for _ in range(int(3.0 / self.dt)):
            if self.press() > F_TOUCH:
                break
            self.z -= SEAT_DESCENT * self.dt
            yield from self.step()

    def rewind(self, goal: float):
        """Lift the free part REWIND_LIFT off the thread start, still pinched, turn it with the hand to the yaw
        ``goal`` (back, or on: ``rewind_goal``) at REWIND_RATE, and settle it again."""
        self.fold()
        z0, n = self.z, max(1, int(T_OPEN / self.dt))
        for k in range(n):
            self.z = z0 + REWIND_LIFT * smooth((k + 1) / n)
            yield from self.step()
        yield from self.turn_to(goal, low=J7_LOW, rate=REWIND_RATE)
        yield from self.settle()

    def rewind_goal(self, psi0: float, stalled: bool) -> float:
        """The yaw command a free part is turned to before it is set down again, after a stroke from ``psi0``: one
        that ran out of wrist range, back to ``psi0``; one that stalled within NEAR of a lead below the capture's
        window, on to where the part is E_AHEAD above the helix (if joint 7 has the room); any other stall, back
        BACKOFF, at most to ``psi0``."""
        if not stalled:
            return psi0
        L, e = self.env.start.L, self.helix_offset()
        on = (E_AHEAD - e) / L
        if -RISE_TOL - NEAR * 2 * math.pi * L <= e < -RISE_TOL and self.H.j7() + on < J7_REACH:
            return self.psi - on
        return min(psi0, self.psi + BACKOFF)

    def stroke(self):
        """One stroke: the wrist turns clockwise, its command at most LAG_MAX ahead of the measured part (an engaged
        part's: held, not turned back, while it lags further), slower while the arm falls behind; the part centred and
        pressed lightly onto the thread start (free) or followed down the helix (engaged); slower and squeezed harder
        once seated.  Near the thread start (``helix_offset`` within NEAR lead below the capture's window) a free part
        turns at START_RATE and holds while it is off the axis, and is set down again once it has held T_WAIT in all
        without turning on (at most MAX_RESEATS times a stroke).  Ends when joint 7 reaches J7_SAFE (free: J7_REACH),
        the hand has turned STROKE, the part is done, or the stroke stalls: the part turns less than STALL_DEG in
        STALL_T s (near the thread start STALL_T_NEAR), the holds not counted (the pads slip, or the part is stuck on
        the thread start).  Returns whether it stalled."""
        H, pil, dt = self.H, self.pilot, self.dt
        t, psi0, yaw_prev, turned = 0.0, self.psi, H.st("yaw"), 0.0
        lift0, z0, eng0, seated0 = H.st("lift"), self.z, H.engaged, H.seated
        best, idle, waited, reseats = 0.0, 0.0, 0.0, 0
        lead = 2 * math.pi * self.env.start.L
        while H.j7() < (J7_SAFE if H.engaged else J7_REACH) and psi0 - self.psi < STROKE:
            if H.engaged and self.done(H):
                return False
            t += dt
            y = H.st("yaw")
            turned += wrap(y - yaw_prev)
            yaw_prev = y
            if H.seated and not seated0:
                seated0 = True
                self.f_sq = SQUEEZE_SEAT_N
            rate = (SEAT_RATE if seated0 else TURN_RATE) * min(1.0, t / TURN_RAMP) * self.pace()
            hold, near = False, not H.engaged and -RISE_TOL - NEAR * lead <= self.helix_offset() <= DROP_TOL
            if near:
                rate = min(rate, START_RATE)
                hold = reseats < MAX_RESEATS and not self.coaxial()
            if turned < best - STALL_DEG * DEG:     # turning on: the stall's and the hold's clocks restart
                best, idle, waited = turned, 0.0, 0.0
            elif hold:
                best, waited = turned, waited + dt
            else:
                idle += dt
                if idle > (STALL_T_NEAR if near else STALL_T):
                    return True
            if hold:
                self.psi = max(self.psi, psi0 + turned)
            else:
                # the lead's bound does not turn the hand back on an engaged part: a cap the pads had slipped on gave
                # back, the bound turned the hand back with it, and the hand unscrewed it until the thread start let
                # it go (cap bottle 1, t3p5, seed 100: 10 deg back in 0.8 s)
                psi = max(self.psi - rate * dt, psi0 + turned - LAG_MAX)
                self.psi = min(self.psi, psi) if H.engaged else psi
            if H.engaged:
                if not eng0:
                    lift0, z0, eng0 = H.st("lift"), self.z, True
                self.z = z0 + (H.st("lift") - lift0)
            yield from self.step()
            dirs, ref, gain = [Z], [0.0 if H.engaged else F_PRESS - self.weight], [GIVE_Z]
            if min(pil.pad_forces()) > 0.5:
                dirs, ref, gain = dirs + [self.closing()], ref + [0.0], gain + [GIVE_C]
            pil.give(dirs, ref=ref, gain=gain)
            if waited > T_WAIT:
                yield from self.reseat()
                waited, idle, reseats = 0.0, 0.0, reseats + 1
        return False

    def open_hand(self, hold: float):
        """Hold the squeeze ``hold`` s, then open the pads OPEN per side.  Returns the open gap."""
        pil = self.pilot
        for _ in range(int(hold / self.dt)):
            yield from self.step()
        held = pil.gap_now()
        g_open = min(held + 2 * OPEN, pil.max_gap)
        n = max(1, int(T_OPEN / self.dt))
        for k in range(n):
            yield from self.step(held + (g_open - held) * smooth((k + 1) / n))
        return g_open

    def flats_yaw(self, ideal: float) -> float:
        """The closing yaw nearest ``ideal`` across two of the part's flats (measured part pose)."""
        q = np.asarray(self.H.st("part_quat"), float)
        return float(self.env._closing_yaw(quat_to_mat(q), ideal))

    def turn_to(self, goal: float, gap: float | None = None, low: float = J7_SAFE, rate: float = SWING_RATE):
        """Turn the hand to the yaw ``goal`` (smoothstep, ``rate`` on average), open at ``gap`` (None: squeezing the
        part), joint 7 kept above -``low``."""
        start, back = self.psi, goal - self.psi
        n = max(1, int(abs(back) / rate / self.dt))
        for k in range(n):
            if back > 0 and self.H.j7() <= -low:
                break
            self.psi = start + back * smooth((k + 1) / n)
            yield from self.step(gap)

    def glide(self, delta: np.ndarray, z: float, gap: float, t: float, guard: bool = False):
        """Move the grasp target to ``delta`` and ``z`` over ``t`` s (smoothstep), open at ``gap``; ``guard``: the
        hand gives sideways to the pads' touch, as in ``close``."""
        d0, z0, n = self.delta.copy(), self.z, max(1, int(t / self.dt))
        for k in range(n):
            s = smooth((k + 1) / n)
            self.delta, self.z = d0 + s * (delta - d0), z0 + s * (z - z0)
            yield from self.step(gap)
            if guard:
                self.pilot.give(list(SIDE))

    def along(self, delta: np.ndarray, z: float, d: float) -> tuple[np.ndarray, float]:
        """The grasp target ``d`` back along the hand's approach axis from ``delta`` and ``z``."""
        u = -self.axes()[0]
        return delta + d * (rot2(-self.psi) @ u[:2]), z + d * float(u[2])

    def back_off(self, d: float, gap: float, t: float = T_BACK):
        """Move the hand ``d`` back along its approach axis over ``t`` s (smoothstep), open at ``gap``."""
        yield from self.glide(*self.along(self.delta, self.z, d), gap, t)

    def centre(self, gap: float, t: float = T_SETTLE):
        """Centre the open hand on the part along its closing axis, midway between the part's extremes within the
        pads' span (its hull at its measured pose), over ``t`` s (smoothstep), open at ``gap``."""
        env, H = self.env, self.H
        A, C = self.axes()
        R = quat_to_mat(np.asarray(H.st("part_quat"), float))
        w = np.asarray(H.st("part_pos"), float) + env.geo.verts @ R.T - H.grasp()
        c = (w @ C)[np.abs(w @ A) <= 0.5 * env.PAD_SPAN]
        if not c.size:
            return
        m = 0.5 * float(c.max() + c.min())
        yield from self.glide(self.delta + m * (rot2(-self.psi) @ C[:2]), self.z + m * float(C[2]), gap, t)

    def regrasp(self, psi0: float, squeeze: float):
        """Open the pads, turn the hand back to the stroke's start ``psi0`` (a part with flats: to the nearest yaw
        across its flats short of it) at the start pinch's tilt again, back at the first grasp's height on the part,
        close and squeeze the part again.  A tilted hand centres itself on the part, backs off BACK_OFF along its
        approach axis, resets its tilt there, turns back, and comes in again guarded along the approach axis to where
        it left."""
        dt = self.dt
        g_open = yield from self.open_hand(0.0)
        self.fold()
        if self.lean0:
            yield from self.centre(g_open)
            home = self.delta.copy(), self.z
            yield from self.back_off(BACK_OFF, g_open)
        reset = bool(self.lean or self.roll)
        self.lean = self.roll = 0.0
        if self.lean0 and reset:               # onto the approach line through ``home`` at the reset tilt
            yield from self.glide(*self.along(*home, BACK_OFF), g_open, T_SETTLE)
        goal = psi0
        if self.period:
            goal = self.flats_yaw(psi0)
            if goal > psi0 + 0.1 * self.period:
                goal -= self.period
        yield from self.turn_to(goal, g_open)
        if self.period and abs(self.psi - goal) > 1e-6:     # stopped short by joint 7: the flats on this side
            goal = self.flats_yaw(self.psi)
            if goal > self.psi:
                goal -= self.period
            yield from self.turn_to(goal, g_open)
        if self.lean0:
            yield from self.glide(*home, g_open, 2 * T_BACK, guard=True)
            self.fold()
        # back to the first grasp's height on the part: the axial admittance's offset, folded in at every stroke's
        # end, raises the grasp otherwise (measured on the nut: 1-2 mm a stroke, the pads on its top edge by the 4th)
        dz = float(np.asarray(self.H.st("part_pos"), float)[2]) + self.grip_z - float(self.H.grasp()[2])
        z0, n = self.z, max(1, int(T_SETTLE / dt))
        for k in range(n):
            self.z = z0 + dz * smooth((k + 1) / n)
            yield from self.step(g_open)
        yield from self.close(g_open, squeeze)

    def close(self, g_open: float, squeeze: float):
        """Close the pads from ``g_open`` at CLOSE_SPEED until both touch the part (the hand gives sideways, so it
        centres on the part), then squeeze it with ``squeeze`` N per pad for T_CLOSE."""
        pil, dt = self.pilot, self.dt
        side = list(SIDE)
        g = g_open
        for _ in range(int(g_open / CLOSE_SPEED / dt) + 1):
            if min(pil.pad_forces()) > 0.5:
                break
            g = max(0.0, g - CLOSE_SPEED * dt)
            yield from self.step(g)
            pil.give(side)
        self.f_sq = squeeze
        self.gap = pil.squeeze_gap(squeeze, pil.gap_now())
        for _ in range(int(T_CLOSE / dt)):
            yield from self.step()
            pil.give(side)
        self.fold()

    def release(self):
        """Open where the part is, rise RETREAT (a tilted hand: centre itself on the part and back off RETREAT along
        its approach axis over T_OUT) and keep still."""
        g_open = yield from self.open_hand(T_HOLD)
        self.fold()
        for _ in range(int(0.3 / self.dt)):
            yield from self.step(g_open)
        if self.lean0:
            yield from self.centre(g_open)
            yield from self.back_off(RETREAT, g_open, T_OUT)
        else:
            z0, n = self.z, max(1, int(T_RISE / self.dt))
            for k in range(n):
                self.z = z0 + RETREAT * smooth((k + 1) / n)
                yield from self.step(g_open)
        for _ in range(int(T_STILL / self.dt)):
            yield from self.step(g_open)

    def run(self):
        """Approach, then strokes until the part is done: between them a free part is turned in the hand and set down
        again (``rewind``), and the hand regrips an engaged one at the last stroke's start (``regrasp``), or after a
        rewind at the first stroke's; then the release."""
        H = self.H
        if H.engaged:                          # the nut starts on the thread: hold it where it is for a step
            yield from self.step()
        else:
            yield from self.approach()
        stalls, rewinds, home = 0, 0, self.psi
        for _ in range(MAX_STROKES):
            psi0 = self.psi
            stalled = yield from self.stroke()
            if H.engaged and self.done(H):
                break
            if not H.engaged:
                if rewinds >= MAX_REWINDS:
                    break
                rewinds += 1
                yield from self.rewind(self.rewind_goal(psi0, stalled))
                continue
            stalls = stalls + 1 if stalled else 0
            if stalls >= 3:
                break
            # after a rewind the stroke that engaged the thread may have started far on: bulb 3 at 80 mm (t2, seed
            # 102), set down ahead with joint 7 at 1.1 rad, then turned 80 deg a stroke from there
            yield from self.regrasp(home if rewinds else psi0, SQUEEZE_SEAT_N if (H.seated or stalls) else SQUEEZE_N)
        yield from self.release()


def screw_on(env, pilot: Pilot, done):
    """The thread experts' policy: screw the held part on until ``done(hand)`` holds (checked every control step once
    the thread has engaged), then release, rise and keep still."""
    yield from Screwing(env, pilot, done).run()


def run(task: str, policy, doc: str, argv=None, arm: dict | None = None) -> int:
    """The experts' command line: ``[variant tokens...] [--seed N] [--episodes N] [--out DIR]``; ``arm``: the arm
    controller's settings for ``make_env``."""
    ap = argparse.ArgumentParser(description=doc.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    name = "-".join([task, *a.tokens])
    env = make_env(name, arm=arm)
    env.robot.tactile_summary_only = True    # the expert reads no tactile grid (the full grid costs 30 ms a step)
    results = []
    for e in range(a.episodes):
        r = Episode(name, seed=a.seed + e, out=a.out).run(policy, env=env)
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0
