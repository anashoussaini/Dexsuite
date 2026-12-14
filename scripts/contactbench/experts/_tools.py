"""Shared parts of the tool-task experts (``cb_*_screw_with_allen_key``, ``cb_*_screw_with_screwdriver``,
``cb_*_nut_with_wrench``).

The tool sits in the hand along the approach axis, on the axis of the Franka's joint 7 (to 0.1 mm and 0.15 deg), so
the hand turns it by turning about the vertical, as ContactBench's expert turns it with joint 7.  ``make_env``'s arm
IK has a posture cost on every joint whose target is the arm's configuration at the IK's first solve after reset,
and it is never updated: turning the hand, that cost pulled joint 7 back towards its start, so the IK turned the hand
with joints 1, 3 and 5 instead.  The elbow swivelled through 90 deg at 45 deg/s, the hand fell up to 5 mm behind its
target, the tool's tip was driven onto the socket's floor, and the hand climbed the tool by up to 13 mm (the drift
past ContactBench's 8 mm, and the tip locks).  The tool experts' IK (``ARM``) gives joint 7 a posture cost of 0 and
holds the other joints at 0.1, so joint 7 alone turns the tool; the drift stays under 0.5 mm.  Near joint 7's limit
(+-166 deg) the IK gives up the grasp point's position to keep the orientation, so a turn is done in strokes with
joint 7 inside +-J7_SAFE: the tool is lifted out of the socket, the hand turned back by a multiple of 90 deg (the
socket's symmetry) and the tool put back in (ContactBench's "liftout, back, re-insert").  The turn back is planned
from the measured joint 7 for the turn left.

Every motion is closed on measured state: the tool's tip and flats (its pose, so a slip in the hand is corrected), the
screw's head and the socket's flats (the screw link's pose), the screw's angle, joint 7, the tool's torque on the
screw (from the contacts: what a wrist torque sensor reads about the tool axis), the contact force on the gripper, the
fingers' squeeze on the tool (held at the task's start squeeze: the soft pads sink, so the finger targets are closed
on it), the tip's depth in the socket, and the tool's lean in the hand (the hand's grasp point off where the
unstrained tool puts it above the tip).  While the tool turns the screw, the arm's tracking lag changes with the
arm's pose; the lean and the depth are integrated into the grasp target so the tool is neither levered sideways nor
pushed onto the socket's floor (both press the tool out of the socket), and a push along the axis past 2 N is
yielded to.  The turn slows down while the hand falls behind its target.  If the tip leaves the socket anyway, the
expert lifts the tool and puts it back in.

The wrench (``drive_nut``) is held across its shank 45 mm from the jaw, so the hand orbits the nut's axis as it
turns: the grasp target is the nut's axis, at the jaw's height, plus the jaw-to-grasp offset (measured with the
wrench free, in the hand frame) turned with the commanded yaw.  The wrench settles in the pinch leaning about the
closing axis, the jaw end down (2.5-4.6 deg), and the 7.5 mm jaw clears the nut by 0.30 mm a side: the throat is
centred on the nut's axis at the middle of the jaw's overlap with the nut (at the jaw's lower face as it goes on, at
the nut's mid-plane once it is on).  The throat's offset from the nut's axis and the jaw's height error are
integrated into the grasp target (the height within 0.6 mm of its value at the stroke's
start, held while the hand reads more than 1 N: the jaw pressed on a flat goes down with the nut, and lifting the
hand then tilts the wrench in the hand), and a push up past 1 N is yielded to.  A stroke in which the hand reads
more than 3 N for 0.2 s ends (the free nut takes millinewtons) and the jaw is re-seated.  An open-end wrench
re-seats every 60 deg (the hex): between strokes the jaw is lifted off on its measured height (its offset in the
hand measured again once it is off the nut), the hand turned back by a multiple of 60 deg about the nut's axis, the
faces squared to the measured flats and the throat centred on the axis (ContactBench's gates: 0.75 deg and
0.15 mm), and the jaw lowered back on.  With the long bolt through the block the fingertips (3.0 mm past the
wrench's lower face) would come below the block's top in the last 4.5 mm of the run-down: there the jaw rides up
the flats so they pass 0.7 mm above it.

ContactBench's in-hand screw expert (appendix_tasks/_screwdriver_table.py, _allen_key.py): hover, align the flats,
lower with a light press, turn in strokes, creep near the seat, torque up to a snug torque, hold it, unwind a few
degrees, lift out, retreat, keep still.  Its wrench expert (appendix_tasks/_wrench_hook.py): square the jaw to the
measured flats, slide it on, swing 60 deg about the bolt, slide off, index back, repeat; torque up to a 30 mN m
stall.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from scripts.contactbench.experts._common import Episode, Pilot, make_env, np1, quat_to_mat, smooth

DEG = math.pi / 180
Z = np.array([0.0, 0.0, 1.0])
# the arm IK's posture cost per joint (make_env's default: 0.02 on every joint): joint 7 free, the others held (at
# 0.5 the arm could not reach the block; at 0.02 with joint 7 free the elbow still swivelled 120 deg)
ARM = {"posture_cost": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0]}
QUARTER = math.pi / 2         # the socket's symmetry
J7_SAFE = 135.0 * DEG         # joint 7 kept inside this (limit 166 deg: past about 150 deg the IK loses the grasp
                              # point by tens of mm, measured with yaw sweeps)
J7_START = 145.0 * DEG        # a stroke may start with joint 7 back to this (estimated one for one with the yaw)
STROKE_RATIO = 0.8            # joint 7 turns about this much per unit of yaw in a stroke (0.6-0.9 measured; the IK
                              # turns the shoulder too), so a stroke turns about its joint-7 room / STROKE_RATIO
SWING_RATE = 40.0 * DEG       # rad/s, mean rate turning back between strokes (smoothstep, peak 60 deg/s; at a steady
                              # 120 deg/s the IK lost the grasp point)
SQUEEZE_N = 10.0              # N per finger on the tool (ContactBench: about 9.5 N per pad for the Allen key, 11-12 N
                              # for the screwdriver); the task's own start squeeze is used where it has one
PINCH_GAIN = 0.3              # per step: the squeeze's error over the finger drive's stiffness, closed on the finger
                              # target (the soft pads sink: the open-loop command gave 7-8 N, not 10-12 N)
HOVER_HIGH = 0.040            # m, the tip above the head after the carry
HOVER = 0.004                 # m, the tip above the head before it goes in
LIFT = 0.010                  # m, the tip above the head while the hand turns back between strokes
DEPTH = 0.0035                # m, the tip's depth in the socket (its walls end at 3.8 mm, the floor at 4.0)
INSERTED = 0.0025             # m, the tip counts as in the socket past this depth
INSERTED_MIN = 0.001          # m, the depth hold acts past this depth (the task's seated depth)
INSERT_SPEED = 0.008          # m/s
PRESS_N = 1.0                 # N, along the screw axis while the tool goes in (ContactBench: 0.5-0.6 N)
GIVE_GAIN = 2e-5              # m/N per step, the admittance along the axis while the tool goes in
DEPTH_HOLD = 0.0033           # m, the tip's depth held while turning (inside the walls, 0.7 mm off the floor)
DEPTH_GAIN = 0.2              # per step: the depth error integrated into the grasp target while turning
AXIAL_MAX = 2.0               # N: past this push along the axis the hand yields (pressing the screw down raises
                              # its thread friction, 1.5 mN m per N, and the torque levers the tool out)
AXIAL_GIVE = 1e-4             # m/N per step
TRIM_GAIN = 0.25              # per step: the tool's lean in the hand (m) integrated into the grasp target
TRIM_MAX = 0.006              # m, across the axis and along it, each
SIDE_MAX = 1.5                # N: past this sideways contact force on the hand (the tool's tip on the socket's wall)
SIDE_GIVE = 5e-5              # the lean trim steps no further into it and yields along it, m/N per step (the pads'
                              # torsion lets the tool turn in the pinch, its lean then no longer measures its strain:
                              # on -l7p5 seed 0 the trim pushed on to 10 N, the tip 1.08 mm off the axis)
LAG_SLOW, LAG_STOP = 0.0010, 0.0025   # m: the turn slows down as the hand falls behind its target by this, to
PACE_MIN = 0.2                        # PACE_MIN of its rate by that (in some poses the IK swings joints 1 and 3
LAG_TAU = 1.0                         # against each other and the hand lags); s: the lag is the tracking error less
                                      # its mean over this (its steady part changes slowly with the pose, the trim
                                      # takes it up)
TURN_RATE = 40.0 * DEG        # rad/s (ContactBench: 60 deg/s strokes; here the IK's lag at 60 deg/s levered the
                              # tool out of the socket now and then)
TURN_RAMP = 0.4               # s, the stroke's rate ramps up from rest over this
CREEP_RATE = 15.0 * DEG       # rad/s within CREEP_ZONE of the seat (ContactBench)
CREEP_ZONE = 25.0 * DEG       # (ContactBench: 15 deg; the hand lags its yaw command by about 6 deg at 60 deg/s)
STROKE_MARGIN = 20.0 * DEG    # a stroke is planned this much longer than the turn left
TAU_LIMIT = 0.060             # N m: the turn does not advance past this torque
SNUG = 0.030                  # N m, the seating torque (ContactBench's SNUG target)
SNUG_GAIN = 0.4               # rad per N m of torque error per control step (the seat and grip give about
                              # 0.5-1 N m per rad together)
SNUG_STEP = 0.3 * DEG         # rad, at most per control step
SNUG_HOLD = 0.5               # s held at the snug torque (ContactBench's seat_hold)
SNUG_TIMEOUT = 3.0            # s
UNWIND = 4.0 * DEG            # rad turned back after a stroke (ContactBench: 4 deg; the tool has about 8 deg of
                              # play in the socket)
SEATED_Q = 0.5 * DEG          # the screw on its seat (the kit's seat tolerance is 1 deg)
BACK_OFF = 198.0 * DEG        # rad, how far to loosen (the check: 180; the 6.5-revolution thread ends at 228)
EXTRACT = 0.030               # m, the tip lifted above the head (ContactBench: 30 mm)
RETREAT = np.array([-0.05, 0.0, 0.05])   # m, then the hand moves back and up (70 mm)
T_CARRY, T_LIFT, T_EXTRACT, T_RETREAT, T_STILL = 2.5, 0.5, 1.0, 1.4, 4.0
NUT_T_STILL = 8.0             # s, the nut expert's last hold: room for the holding test (0.3 s settle, two 1 s
                              # windows) to run twice; the episode ends at the success, the long bolt's at ~240 s
                              # of the 300 s horizon
T_CENTRE = 0.8                # s, at most per centring pass above the socket
CENTRE_PASSES = 3
CENTRED = 0.0004              # m, the tip this close to the screw axis before it goes in
RETRIES = 3                   # insertions tried before giving up


def yaw(v) -> float:
    return math.atan2(float(v[1]), float(v[0]))


def wrap(a: float, period: float = 2 * math.pi) -> float:
    return (a + period / 2) % period - period / 2


def glide(pilot: Pilot, p0, p1, q, gap, seconds: float):
    """The grasp target from p0 to p1 (smoothstep) in ``seconds``, without waiting for the arm."""
    n = max(1, int(seconds / pilot.env.control_dt))
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    for k in range(n):
        yield pilot.action(p0 + (p1 - p0) * smooth((k + 1) / n), q, gap)


class Hand:
    """The hand pointing down, turned about the vertical, and the tool in it (all measured)."""

    def __init__(self, env, pilot: Pilot):
        self.env, self.pilot = env, pilot

    def yaw(self, near: float = 0.0) -> float:
        """The closing axis's yaw (rad), unwrapped near ``near``."""
        left, right = self.pilot._pads()
        return near + wrap(yaw(right - left) - near)

    def j7(self) -> float:
        return float(np1(self.env.robot.arm_ent.get_dofs_position())[6])

    def quat(self, psi: float) -> np.ndarray:
        return self.pilot.quat_for(-Z, [math.cos(psi), math.sin(psi), 0.0])

    def wrist_R(self) -> np.ndarray:
        return quat_to_mat(self.pilot._wrist()[1])

    def gp_hand(self) -> np.ndarray:
        """The grasp point fixed in the hand (where the pads meet with the fingers centred): unlike the pads'
        midpoint it moves off the tool when the fingers give along the closing axis."""
        p, q = self.pilot._wrist()
        return p + quat_to_mat(q) @ self.pilot.grasp_w

    def tip(self) -> np.ndarray:
        return np1(self.env.tool_tip()[0])

    def tool_flat_yaw(self) -> float:
        return yaw(np1(self.env.tool_tip()[2]))

    def gp_for_tip(self, tip_target) -> np.ndarray:
        """The grasp-point target that puts the tool's tip at ``tip_target`` (the tip's measured offset)."""
        return np.asarray(tip_target, float) - (self.tip() - self.pilot.grasp_now())

    def screw(self):
        """(head top centre, socket flats' yaw, screw angle off its seat), measured."""
        head, _, flat = (np1(x) for x in self.env.screw_head())
        return head, yaw(flat), float(np1(self.env.part_q())[0])

    def depth(self) -> float:
        """How deep the tool's tip is below the head's top (m)."""
        return float(self.screw()[0][2] - self.tip()[2])

    def torque(self) -> float:
        """The tool's torque on the screw, the loosening way positive (N m)."""
        return float(np1(self.env.drive_torque())[0])

    def aligned_yaw(self, psi_h: float) -> float:
        """A hand yaw that puts the tool's flats on the socket's (mod 90 deg), from the measured tool and screw."""
        _, socket, _ = self.screw()
        return socket - (self.tool_flat_yaw() - psi_h)


class Pinch:
    """Closes the finger targets of the expert's actions on the measured squeeze (``newtons`` per finger, along
    the closing axis): the pads are soft, so how far the drive must close for a force depends on how far they sink
    into the tool."""

    def __init__(self, env, pilot: Pilot, newtons: float):
        self.env, self.newtons = env, float(newtons)
        self.kp = float(getattr(env, "GRIP_KP", None) or 4000.0)
        self.q_max = float(pilot.q_max)
        self.sign = torch.tensor([1.0 if float(h) > 0 else -1.0 for h in np1(env.robot.gripper.q_hi)])
        self.q = None

    def __call__(self, a: torch.Tensor) -> torch.Tensor:
        a = a.clone()
        if self.q is None:
            self.q = float(a[7:].abs().mean())
        err = self.newtons - float(np1(self.env.squeeze_on_tool()).mean())
        self.q = min(self.q_max, max(0.0, self.q - PINCH_GAIN * err / self.kp))
        a[7:] = (self.sign * self.q).to(a.dtype)
        return a


def drive_screw(env, pilot: Pilot, tighten: bool):
    """Drive the env's screw with the tool in the hand: tighten it onto its seat and snug it, or back it off
    BACK_OFF; then lift the tool out, retreat and keep still (the task runs its holding test).  The squeeze is held
    at the task's start squeeze (10 N per finger for the Allen key, 12 N for the screwdriver) on its measured value
    throughout."""
    pinch = Pinch(env, pilot, float(getattr(env, "START_SQUEEZE", SQUEEZE_N)))
    for a in _drive_screw(env, pilot, tighten):
        yield pinch(a)


def _drive_screw(env, pilot: Pilot, tighten: bool):
    H = Hand(env, pilot)
    dt = env.control_dt
    sign = -1.0 if tighten else 1.0          # tightening turns clockwise seen from above (right-hand thread)
    j7_end = -sign * J7_SAFE                 # joint 7 rises as the hand turns clockwise
    gap = pilot.squeeze_gap(SQUEEZE_N, env.GRIP.width)
    start = pilot.grasp_now()
    psi = H.yaw()
    yield from pilot.hold(start, H.quat(psi), gap, 0.3)
    head, _, _ = H.screw()
    yield from glide(pilot, start, H.gp_for_tip(head + Z * HOVER_HIGH), H.quat(psi), gap, T_CARRY)
    lean0 = {}                               # the grasp point less the tip, in the wrist frame, the tool hanging free

    def lean() -> np.ndarray:
        """How far the hand's grasp point is off where the unstrained tool puts it above the tip (m, world)."""
        return (H.gp_hand() - H.tip()) - H.wrist_R() @ lean0["off"]

    def in_socket(psi_c: float, z_off: float = 0.0, hold: bool = False, pull: bool = True):
        """The action holding the tool's tip DEPTH - z_off in the measured head, the tool unstrained in the hand;
        ``hold``: and the tip at DEPTH_HOLD from its measured depth (the arm's height error changes as it turns);
        without ``pull`` the depth hold only lowers the hand (the snug: the torqued tip sticks in the socket, and
        raised for its 0.04 mm past DEPTH_HOLD the hand drew the screw up off its seat with 1.2 N, ``-l6p5`` seed 1
        with the screwdriver).  Past SIDE_MAX of sideways force on the hand the lean trim yields to it."""
        e = lean()
        f = pilot.hand_force()
        step = -TRIM_GAIN * e[:2]
        side = float(np.linalg.norm(f[:2]))
        if side > SIDE_MAX:              # the tool pushes the hand along u: no step against it, and give way along it
            u = f[:2] / side
            step = step - u * min(0.0, float(step @ u)) + u * SIDE_GIVE * (side - SIDE_MAX)
        pilot.trim[:2] += step
        depth = H.depth()
        if hold and depth >= INSERTED_MIN:
            err = DEPTH_HOLD - depth
            pilot.trim[2] -= DEPTH_GAIN * (err if pull else max(0.0, err))
            push = float(f[2])
            if push > AXIAL_MAX:
                pilot.bias[2] += AXIAL_GIVE * (push - AXIAL_MAX)
        n = float(np.linalg.norm(pilot.trim[:2]))
        if n > TRIM_MAX:
            pilot.trim[:2] *= TRIM_MAX / n
        pilot.trim[2] = min(TRIM_MAX, max(-TRIM_MAX, float(pilot.trim[2])))
        head, _, _ = H.screw()
        p = head - Z * (DEPTH - z_off) + H.wrist_R() @ lean0["off"]
        return pilot.action(p, H.quat(psi_c), gap)

    def tracking_error() -> np.ndarray:
        """The grasp target commanded less the hand's grasp point (m, world)."""
        return pilot.last_p + pilot.bias + pilot.trim - H.gp_hand()

    steady = {}                              # the tracking error's mean (LAG_TAU), from the stroke's start

    def pace() -> float:
        """The share of the turning rate the arm keeps up with: 1 while its tracking error stays within LAG_SLOW of
        its mean, down to PACE_MIN past LAG_STOP."""
        e = tracking_error()
        lag = float(np.linalg.norm(e - steady["e"]))
        steady["e"] = steady["e"] + (e - steady["e"]) * min(1.0, dt / LAG_TAU)
        return min(1.0, max(PACE_MIN, (LAG_STOP - lag) / (LAG_STOP - LAG_SLOW)))

    def press():
        pilot.give([Z], ref=[PRESS_N], gain=GIVE_GAIN)

    def room(j7: float) -> float:
        """How far joint 7 may turn from ``j7`` in a stroke before it reaches J7_SAFE."""
        return sign * (j7 - j7_end)

    def plan(psi_h: float, need: float) -> float:
        """The hand yaw for the next stroke: the tool's flats on the socket's, turned back by as few quarter turns as
        give the stroke room to turn ``need`` (or as many as joint 7 allows, the next stroke turns the rest)."""
        j7 = H.j7()
        psi_s = psi_h + wrap(H.aligned_yaw(psi_h) - psi_h, QUARTER)
        for _ in range(4):
            if room(j7 - (psi_s - psi_h)) >= STROKE_RATIO * need:
                break
            back = psi_s - sign * QUARTER
            if abs(j7 - (back - psi_h)) > J7_START:
                break
            psi_s = back
        return psi_s

    def swing(psi_from: float, psi_to: float):
        """Turn the hand about its grasp point (the tool out of the socket), smoothly at SWING_RATE on average."""
        p = pilot.last_p
        n = max(1, int(abs(psi_to - psi_from) / SWING_RATE / dt))
        for k in range(n):
            yield pilot.action(p, H.quat(psi_from + (psi_to - psi_from) * smooth((k + 1) / n)), gap)

    def engage(psi: float, need: float):
        """Turn to the stroke's start above the head, centre the tip, lower it into the socket.  Returns the hand
        yaw commanded."""
        for attempt in range(RETRIES):
            psi_h = H.yaw(psi)
            psi_s = plan(psi_h, need) + (0.0, 1.5, -1.5)[attempt] * DEG
            pilot.bias, pilot.trim = np.zeros(3), np.zeros(3)    # the socket's corrections do not apply here
            yield from swing(psi_h, psi_s)
            for _ in range(CENTRE_PASSES):     # centre the tip over the socket from its measured position
                head, _, _ = H.screw()
                yield from pilot.reach(H.gp_for_tip(head + Z * HOVER), H.quat(psi_s), gap, timeout=T_CENTRE)
                off = H.tip() - head
                if np.linalg.norm(off[:2]) < CENTRED:
                    break
            lean0["off"] = H.wrist_R().T @ (H.gp_hand() - H.tip())
            n = max(1, int((HOVER + DEPTH) / INSERT_SPEED / dt))
            for k in range(n):
                yield in_socket(psi_s, (HOVER + DEPTH) * (1 - (k + 1) / n))
                press()
            for _ in range(int(0.3 / dt)):
                yield in_socket(psi_s)
                press()
            if H.depth() >= INSERTED:
                return psi_s
            yield from lift(psi_s)
            psi = psi_s
        return psi

    def lift(psi_c: float):
        """The tip out of the socket to LIFT above the head, on the axis."""
        n = max(1, int(T_LIFT / dt))
        for k in range(n):
            yield in_socket(psi_c, (DEPTH + LIFT) * smooth((k + 1) / n))

    def unwind(psi_c: float, steps: int):
        for k in range(steps):
            yield in_socket(psi_c - sign * UNWIND * (k + 1) / steps, hold=True)
        return psi_c - sign * UNWIND

    def left(q: float) -> float:
        return (q if tighten else BACK_OFF - q) + STROKE_MARGIN

    psi = yield from engage(psi, left(H.screw()[2]))
    steady["e"] = tracking_error()
    phase, snug_t, hold_t, stroke_t = "turn", 0.0, 0.0, 0.0
    for _ in range(int(env.horizon)):
        _, _, q = H.screw()
        tau = H.torque()
        if phase == "turn":
            if (q <= SEATED_Q) if tighten else (q >= BACK_OFF):
                if not tighten:
                    break
                phase = "snug"
            elif -sign * H.j7() >= J7_SAFE or H.depth() < INSERTED_MIN:
                # the stroke's end (or the tip has left the socket): unwind, lift out, turn back by a multiple of
                # 90 deg, put the tool back in
                psi = yield from unwind(psi, 4)
                yield from lift(psi)
                psi = yield from engage(psi, left(H.screw()[2]))
                steady["e"] = tracking_error()
                stroke_t = 0.0
                continue
            else:
                rate = CREEP_RATE if (tighten and q < CREEP_ZONE) else TURN_RATE
                stroke_t += dt
                if sign * tau < TAU_LIMIT:
                    psi += sign * rate * min(1.0, stroke_t / TURN_RAMP) * pace() * dt
        if phase == "snug":
            tight = -tau                          # the tightening torque
            psi += sign * max(-SNUG_STEP, min(SNUG_STEP, SNUG_GAIN * (SNUG - tight)))
            snug_t += dt
            hold_t = hold_t + dt if tight >= 0.9 * SNUG else hold_t
            if hold_t >= SNUG_HOLD or snug_t >= SNUG_TIMEOUT:
                break
        yield in_socket(psi, hold=True, pull=phase != "snug")
    # unwind a few degrees (the tool lets go of the socket's flats), lift out, retreat, keep still
    psi = yield from unwind(psi, 6)
    n = max(1, int(T_EXTRACT / dt))
    for k in range(n):
        yield in_socket(psi, (DEPTH + EXTRACT) * smooth((k + 1) / n))
    up = pilot.last_p
    away = up + RETREAT
    yield from glide(pilot, up, away, H.quat(psi), gap, T_RETREAT)
    yield from pilot.hold(away, H.quat(psi), gap, T_STILL)


# ── the wrench on a nut ──────────────────────────────────────────────────────────────────────────────────────────
SIXTH = math.pi / 3           # the hex's symmetry: the jaw re-seats on the next flats every 60 deg
NUT_TURN_RATE = 75.0 * DEG    # rad/s, a stroke, slowed down by the arm's lag (LAG_SLOW, LAG_STOP) to about 37 deg/s:
                              # the throat stays within 0.05 mm of the nut's axis.  Turning faster (the lag
                              # thresholds 3 and 8 mm: 56 deg/s) the IK turned the hand with joints 1, 3 and 5 as
                              # well (the elbow swivelled 40 deg in a stroke) and joint 7 ran on 25 deg past the
                              # stroke's end, to its limit, where the IK lets the jaw come off
NUT_SWING_RATE = 90.0 * DEG   # rad/s mean, turning back with the jaw lifted clear (slowed the same way: 37 deg/s)
NUT_CREEP = 30.0 * DEG        # within this of the seat a stroke slows to NUT_CREEP_RATE (ContactBench's
NUT_CREEP_RATE = 25.0 * DEG   # SEATED_RATE)
NUT_SNUG = 0.034              # N m, the torque-up target (ContactBench stalls at 30 mN m)
NUT_SNUG_RATE = 2.0 * DEG     # rad/s: on the seat the hand turns on at this from its measured yaw while the torque is
NUT_SNUG_OVER = 2.0           # under NUT_SNUG, holds while it is under NUT_SNUG_OVER x NUT_SNUG, and turns back past
                              # that.  The hand drives the nut through the handle, against the arm's stiffness along
                              # the grasp point's arc (about 9 N m per rad); the screws' snug (0.4 rad per N m, 0.3 deg
                              # steps) from the stroke's 2.3-2.5 deg lead banged the jaw on the flats at 70-154 mN m
                              # (llong seed 1, the jaw 2.5 mm on the flats).  The seated nut sticks and slips: the
                              # torque builds with how far it is turned past the seat (23 mN m at 1.8 deg on l7)
NUT_SNUG_HOLD = 0.4           # s held above 0.92 NUT_SNUG
NUT_SNUG_TIMEOUT = 6.0        # s
NUT_TAU_LIMIT = 0.060         # N m: the stroke does not advance past this torque
NUT_BACK_OFF = 120.0 * DEG    # loosening (ContactBench: 100 deg; the task checks 90)
JAW_CLEAR = 0.0015            # m, the jaw's lower face above the seat (ContactBench: 1 mm; the arm's height error
                              # while the hand turns is a few tenths of a mm)
JAW_DROP = 0.00025            # m, the jaw's lower face below the nut's while the nut is up the thread (the 7.5 mm jaw
                              # and the 7.0 mm nut share their mid-plane)
JAW_HOVER = 0.002             # m, the jaw's lower face above the nut's top and the bolt's end while it is squared
JAW_SWING = 0.004             # m, the same while the hand turns back (the bolt's end stands up to 16 mm above the
                              # nut's top; at the swing's pace the arm's height error is under 2 mm)
JAW_UP = 0.012                # m, above the nut's top at the end (the task checks 10 mm)
JAW_HIGH = 0.025              # m, above the swing height at the end of the carry
LOWER_SPEED = 0.012           # m/s, the jaw from JAW_HOVER above the nut's top onto the nut
DROP_SPEED = 0.030            # m/s, the jaw lifted clear, down to the hover and past the bolt's end
NUT_CENTRED = 0.00015         # m, the throat's centre on the nut's axis before the jaw goes on (ContactBench's
                              # LAT_TOL)
NUT_SQUARE = 0.75 * DEG       # the faces on the flats before the jaw goes on (ContactBench's gate)
NUT_TRIM_GAIN = 0.2           # per step: the throat's offset from the nut's axis into the grasp target
NUT_TRIM_MAX = 0.004          # m
NUT_Z_SPAN = 0.0006           # m: in a stroke the height trim stays within this of its value at the stroke's start
                              # (the arm's height error varies by 0.5 mm over a stroke).  Unbounded, it lifted the
                              # hand 5.5 mm in 3 s while the jaw, pressed on a flat, went down with the nut: the
                              # wrench tilted in the hand (2 mm of drift) and the jaw bore on the nut with 19 N
NUT_LOAD_N = 1.0              # N of net force on the hand in a stroke: the height trim holds (the free nut takes mN)
NUT_LOAD_MAX = 3.0            # N for NUT_LOAD_T s in a stroke: the jaw bears on the nut; the stroke ends, the jaw is
NUT_LOAD_T = 0.2              # lifted off, its offset in the hand measured again, and put back on
NUT_SETTLED = 0.00015         # m: after the jaw goes on, its height held until within this of its height on the nut
T_ON_SETTLE = 1.0             # s, at most
NUT_AXIAL_MAX = 1.0           # N: past this push up the hand yields (the jaw on the nut's top)
NUT_GIVE_MAX = 0.003          # m, at most (reset at every engagement)
NUT_RELEASED = 0.5 * DEG      # after a stroke the faces are squared to the flats to this (the jaw's 0.6 mm clearance
                              # lets the nut turn 4 deg in it), the nut still, before the jaw is lifted: with a fixed
                              # 2 deg unwind the hand ran on 2-3 deg past the stroke's end and the lifting jaw turned
                              # the nut 2-4 deg off the flats (the task allows 2 deg of turning without the tool)
T_RELEASE = 1.0               # s, at most
NUT_DECEL = 10.0 * DEG        # a stroke slows down over its last this much of joint 7's room
NUT_LOST = 0.0012             # m: the throat's centre this far off the nut's axis, the jaw has come off
TIP_CLEAR = 0.0007            # m: with the long bolt through the block, the fingers' lowest point kept this far
                              # above the block's top: near the seat the jaw rides up the flats (at the seat over 3.5
                              # of their 7.0 mm; the task checks 3 mm).  Measured on the fingers' collision vertices:
                              # their lowest point is 3.22-3.28 mm below the jaw's lower face (the pads' tips, 3.0 mm
                              # nominal; the hand leans with the wrench); on loosen seed 1, the jaw lowered 0.46 mm
                              # past its height and the finger frame touched the block with 4.0 N
NUT_DEEP = 0.00025            # m: with the long bolt, near the seat the jaw goes this far past the task's 3 mm on the
TIP_MIN = 0.0003              # flats where the fingertips can stay at least TIP_MIN above the block (TIP_CLEAR gave
                              # 2.92-2.98 mm on loosen seed 101: the nut broke free with the jaw short of 3 mm)
JAW_EASE = 0.002              # m: the jaw comes down onto the nut at LOWER_SPEED to this above its height on the nut,
EASE_SPEED = 0.002            # m/s, and the rest at this, its measured height's error integrated into the grasp
                              # target.  The arm's height error changes with its height: with JAW_EASE 0.8 mm and the
                              # hover's trim the jaw ran 0.73 mm past its height (the long bolt's fingertips touched
                              # the block with 8.7 N, llong seed 1 from 0.15 turns off the seat)
NUT_ABOVE = 0.0002            # m: on the way down the faces are kept square to the flats until the jaw is this close
                              # above the nut's top
JAW_FLOOR = 0.0005            # m: the wrench's lowest point near the nut kept this far above the seat.  The lean
                              # in the pinch can jump in a stroke: on l7 seed 1 it grew 1.8 deg near the seat, the
                              # throat dropped 1.3 mm past the height trim's span and the jaw's far end pressed on
                              # the bolt's head with 15.7 N
JAW_FLOOR_R = 0.011           # m: the wrench's vertices this close to the nut's axis (the bolt's head, 9 mm to its
                              # corners)
T_SQUARE = 2.0                # s, at most squaring and centring the jaw above the nut
T_NUT_CARRY = 3.0             # s
NUT_RETREAT = 0.045           # m along the handle, away from the nut, after the lift (and 30 mm up)
LOG = bool(os.environ.get("CB_TOOLS_LOG"))   # print the nut expert's phases (debugging)


def _log(env, *msg) -> None:
    if LOG:
        print(f"[{float(np1(env._t_ep)[0]):7.2f}]", *msg, flush=True)


class NutHand(Hand):
    """The hand, the wrench in it, the nut and the bolt (all measured)."""

    def __init__(self, env, pilot: Pilot):
        super().__init__(env, pilot)
        from dexsuite.environments.single.contactbench.tools import NUT_HALF

        self.nut_half = NUT_HALF
        self.engaged = float(env.SEATED_DEPTH)     # the task's jaw-on-the-flats depth
        a = self.wrist_R() @ pilot.approach_w
        self.finger_drop = pilot.tip_reach - float((self.tip() - self.gp_hand()) @ a)   # past the jaw's lower face
        hand = env.robot.hand_ent
        self._finger_v = np.concatenate([np.arange(g.vert_start, g.vert_start + g.n_verts) - hand.vert_start
                                         for g in hand.geoms if "left" in g.link.name or "right" in g.link.name])

    def finger_low(self) -> float:
        """The height of the fingers' lowest collision vertex (the pads and the frames they sit on, m)."""
        return float(np1(self.env.robot.hand_ent.get_verts()).reshape(-1, 3)[self._finger_v][:, 2].min())

    def nut(self):
        """(top centre, flats' yaw, turn off the seat, seat height), measured."""
        top, _, flat = (np1(x) for x in self.env.fastener_face())
        return top, yaw(flat), float(np1(self.env.part_q())[0]), float(np1(self.env.seat_height())[0])

    def rise(self) -> float:
        return float(np1(self.env.part_rise())[0])

    def bolt_top(self) -> float:
        """The height of the bolt's end (or of the block's top, if higher): the top of the pair's fixed links."""
        part = self.env._part_link.idx
        return max(float(np1(l.get_AABB()).reshape(2, 3)[1, 2]) for l in self.env.blk.entity.links if l.idx != part)

    def clear_z(self, h: float) -> float:
        """The jaw's lower face ``h`` above the nut's top and the bolt's end."""
        return max(float(self.nut()[0][2]), self.bolt_top()) + h

    def on_z(self) -> float:
        """The jaw's lower-face height on the nut: the jaw's mid-plane on the nut's, at least JAW_CLEAR above the
        seat; with the long bolt through the block (the seat is the block's top, under the fingers) the fingertips
        at least TIP_CLEAR above it, or less where that leaves the jaw short of the task's depth and NUT_DEEP: down to
        TIP_MIN."""
        top, _, _, seat = self.nut()
        z = max(top[2] - 2 * self.nut_half - JAW_DROP, seat + JAW_CLEAR)
        if self.env.bolt() == "llong":
            drop = max(self.finger_drop, float(self.tip()[2]) - self.finger_low())
            deep = top[2] - self.engaged - NUT_DEEP
            z = max(z, min(seat + drop + TIP_CLEAR, max(deep, seat + drop + TIP_MIN)))
        return z

    def jaw_low(self) -> float:
        """The height of the wrench's lowest collision vertex within JAW_FLOOR_R of the nut's axis (m)."""
        V = np1(self.env.tool.entity.get_verts()).reshape(-1, 3)
        top = self.nut()[0]
        near = ((V[:, :2] - top[:2]) ** 2).sum(-1) < JAW_FLOOR_R ** 2
        return float(V[near, 2].min()) if near.any() else math.inf

    def depth(self) -> float:
        """The nut's top above the jaw's lower face (m)."""
        return float(self.nut()[0][2] - self.tip()[2])

    def throat_at(self, z: float) -> np.ndarray:
        """The point of the throat's axis at height ``z``."""
        tip = self.tip()
        d = np1(self.env.tool_tip()[1])
        return tip + d * (z - tip[2]) / d[2]

    def axis_at(self, z: float) -> np.ndarray:
        """The point of the nut's axis at height ``z``."""
        top, n = (np1(x) for x in self.env.fastener_face()[:2])
        return top + n * (z - top[2]) / n[2]

    def centre_z(self) -> float:
        """The height at which the throat is centred on the nut: the middle of the jaw's overlap with the nut (the
        nut's mid-plane once the jaw is on), the jaw's lower face while the jaw is above the nut.  The wrench leans
        2.5-4.6 deg in the pinch: centred at the jaw's lower face, the throat bore on the nut's top once the jaw was
        on (7.3 mm x tan 4 deg = 0.5 mm against 0.30 mm of clearance); centred at the nut's mid-plane, the jaw's lower
        edge landed on the nut's top (1-4 N, the nut turned 0.3-1.1 deg a step before the jaw was 3 mm on)."""
        top, tip = float(self.nut()[0][2]), float(self.tip()[2])
        return tip if tip >= top else 0.5 * (top + max(tip, top - 2 * self.nut_half))

    def off_axis(self) -> np.ndarray:
        """The throat's axis off the nut's axis at ``centre_z`` (horizontal, m)."""
        z = self.centre_z()
        return (self.throat_at(z) - self.axis_at(z))[:2]


    def square_err(self) -> float:
        """The faces' angle to the nearest flats (rad): the hand turned by this squares them."""
        return wrap(self.nut()[1] - self.tool_flat_yaw(), SIXTH)

    def handle_yaw(self) -> float:
        """The direction from the jaw to the grasp point (rad)."""
        return yaw(self.gp_hand() - self.tip())

    def reach_r(self) -> float:
        return float(np.linalg.norm((self.gp_hand() - self.tip())[:2]))


def drive_nut(env, pilot: Pilot, tighten: bool):
    """Turn the env's nut with the wrench in the hand: run it down its thread in strokes about the bolt's axis, the
    jaw lifted clear, turned back by a multiple of 60 deg and put back on square to the measured flats between
    strokes; torque it up on its seat, or back it off NUT_BACK_OFF; then lift the jaw off, retreat and keep still
    (the task runs its holding test).  The squeeze is held at the task's start squeeze on its measured value."""
    pinch = Pinch(env, pilot, float(getattr(env, "START_SQUEEZE", SQUEEZE_N)))
    for a in _drive_nut(env, pilot, tighten):
        yield pinch(a)


def _drive_nut(env, pilot: Pilot, tighten: bool):
    H = NutHand(env, pilot)
    dt = env.control_dt
    sign = -1.0 if tighten else 1.0          # tightening turns clockwise seen from above (right-hand thread)
    j7_end = -sign * J7_SAFE                 # joint 7 rises as the hand turns clockwise
    L = float(env.blk_v.thread["L_m_per_rad"])
    gap = pilot.squeeze_gap(SQUEEZE_N, env.GRIP.width)
    psi = H.yaw()
    yield from pilot.hold(pilot.grasp_now(), H.quat(psi), gap, 0.3)
    off0 = {"h": H.wrist_R().T @ (H.gp_hand() - H.tip())}   # the jaw's offset to the grasp point, in the hand frame
    cmd = {"z": float(H.tip()[2])}                         # the jaw's height last commanded
    zlim = {"lo": -NUT_TRIM_MAX, "hi": NUT_TRIM_MAX}       # the height trim's bounds (narrowed in a stroke)

    def in_jaw(psi_c: float, z_t: float | None = None, xy: bool = True, z: bool = True):
        """The action putting the throat's centre on the nut's axis with the jaw's lower face at ``z_t`` (default: on
        the nut), the hand at yaw ``psi_c``: the grasp point orbits the nut's axis as the hand turns.  ``xy``, ``z``:
        integrate the throat's offset from the axis, the jaw's height error, into the grasp target (only while the
        target holds still or creeps: a moving target's lag would wind them up).  On the nut the axial give stops
        short of lifting the jaw within NUT_DEEP / 2 of the task's depth."""
        top = H.nut()[0]
        on = z_t is None
        z_t = H.on_z() if on else z_t
        cmd["z"] = z_t
        jaw = H.tip()
        if xy:
            pilot.trim[:2] -= NUT_TRIM_GAIN * H.off_axis()
            n = float(np.linalg.norm(pilot.trim[:2]))
            if n > NUT_TRIM_MAX:
                pilot.trim[:2] *= NUT_TRIM_MAX / n
        if z:
            pilot.trim[2] = min(zlim["hi"], max(zlim["lo"], float(pilot.trim[2]) - DEPTH_GAIN * (jaw[2] - z_t)))
        short = H.nut()[3] + JAW_FLOOR - H.jaw_low()
        if short > 0.0:                  # the wrench has leaned lower in the pinch: lift it off the seat, past the span
            pilot.trim[2] = float(pilot.trim[2]) + short
            zlim["hi"] = max(zlim["hi"], float(pilot.trim[2]))
        push = float(pilot.hand_force()[2])
        give_max = NUT_GIVE_MAX
        if on:
            give_max = min(give_max, max(0.0, float(top[2]) - z_t - H.engaged - 0.5 * NUT_DEEP))
        if push > NUT_AXIAL_MAX:
            pilot.bias[2] = float(pilot.bias[2]) + AXIAL_GIVE * (push - NUT_AXIAL_MAX)
        pilot.bias[2] = min(give_max, float(pilot.bias[2]))
        q = H.quat(psi_c)
        p = np.array([top[0], top[1], z_t]) + quat_to_mat(q) @ off0["h"]
        return pilot.action(p, q, gap)

    def tracking_error() -> np.ndarray:
        return pilot.last_p + pilot.bias + pilot.trim - H.gp_hand()

    steady = {}

    def pace() -> float:
        e = tracking_error()
        lag = float(np.linalg.norm(e - steady["e"]))
        steady["e"] = steady["e"] + (e - steady["e"]) * min(1.0, dt / LAG_TAU)
        return min(1.0, max(PACE_MIN, (LAG_STOP - lag) / (LAG_STOP - LAG_SLOW)))

    def room(j7: float) -> float:
        return sign * (j7 - j7_end)

    def plan(psi_h: float, need: float) -> float:
        """The hand yaw for the next stroke: square to the measured flats, turned back by as many sixths as give the
        stroke room for ``need`` (the fewest), or the most room joint 7 allows."""
        j7 = H.j7()
        psi_a = psi_h + H.square_err()
        cands = []
        for k in range(-1, 7):
            psi_s = psi_a - sign * k * SIXTH
            j7_s = j7 - (psi_s - psi_h)
            if abs(j7_s) > J7_START:
                continue
            cands.append((k, room(j7_s), psi_s))
        if not cands:
            return psi_a
        enough = [c for c in cands if c[1] >= need]
        best = min(enough) if enough else max(cands, key=lambda c: (c[1], -c[0]))
        _log(env, f"plan: {best[0]} sixths back, room {math.degrees(best[1]):.0f} deg for {math.degrees(need):.0f}")
        return best[2]

    def move_z(psi_c: float, z_to: float, speed: float, xy: bool = True, square: bool = False, z: bool = False):
        """The jaw's height command from where it stands to ``z_to`` at ``speed`` on average, the throat on the nut's
        axis; ``square``: the faces kept square to the flats while the jaw is above the nut; ``z``: the jaw's height
        error integrated (slow moves only).  Returns the hand yaw."""
        z0 = cmd["z"]
        n = max(2, int(abs(z_to - z0) / speed / dt))
        for k in range(n):
            if square and H.depth() < -NUT_ABOVE:
                psi_c += 0.3 * H.square_err()
            yield in_jaw(psi_c, z0 + (z_to - z0) * smooth((k + 1) / n), xy=xy, z=z)
        return psi_c

    def square_up(psi_s: float, z_h: float):
        """Hold the jaw at ``z_h`` (above the nut) and turn the hand until the faces stand square to the flats and the
        throat is centred on the axis, T_SQUARE at most.  Returns the hand yaw."""
        ok = 0
        for _ in range(int(T_SQUARE / dt)):
            psi_s += 0.3 * H.square_err()
            yield in_jaw(psi_s, z_h)
            ok = ok + 1 if (np.linalg.norm(H.off_axis()) < NUT_CENTRED and abs(H.square_err()) < NUT_SQUARE) else 0
            if ok >= 4:
                break
        return psi_s

    def remeasure():
        """The jaw's offset to the grasp point measured again (the wrench can shift in the hand while the jaw bears
        on the nut), the trim set to the arm's present tracking error: the jaw's measured height commanded next keeps
        the command where it was."""
        e = tracking_error()
        off0["h"] = H.wrist_R().T @ (H.gp_hand() - H.tip())
        pilot.trim = e - pilot.bias
        cmd["z"] = float(H.tip()[2])

    def lift(psi_c: float, z_to: float):
        """The jaw up to ``z_to`` on its measured height: lifted off the nut at LOWER_SPEED (the faces kept square to
        the flats, the throat centred as its overlap with the nut shrinks), then at DROP_SPEED, held still, its offset
        re-measured off the nut, and lifted again while short.  Returns the hand yaw."""
        for _ in range(3):
            if float(H.tip()[2]) >= z_to - 0.0005:
                break
            z_off = float(H.nut()[0][2]) + 0.0005
            while H.depth() > -0.0005 and cmd["z"] < min(z_off, z_to):
                psi_c += 0.3 * H.square_err()
                yield in_jaw(psi_c, min(z_off, z_to, cmd["z"] + LOWER_SPEED * dt), z=False)
            z0 = cmd["z"]
            n = max(2, int(abs(z_to - z0) / DROP_SPEED / dt))
            for k in range(n):
                yield in_jaw(psi_c, z0 + (z_to - z0) * smooth((k + 1) / n), z=False)
            for _ in range(4):
                yield in_jaw(psi_c, z_to, xy=False, z=False)
            remeasure()
        return psi_c

    def swing(psi_from: float, psi_to: float, z_t: float):
        """Turn the hand about the nut's axis with the jaw at ``z_t`` (clear of the nut and the bolt), NUT_SWING_RATE
        on average, slowed while the arm falls behind."""
        span = abs(psi_to - psi_from)
        steady["e"] = tracking_error()
        u = 0.0
        while span > 1e-4 and u < 1.0:
            u = min(1.0, u + NUT_SWING_RATE * pace() * dt / span)
            yield in_jaw(psi_from + (psi_to - psi_from) * smooth(u), z_t, xy=False, z=False)

    def release(psi_c: float):
        """Turn the hand until the faces stand square to the flats (off them) and the nut has stopped; returns the
        hand yaw."""
        still, q_prev = 0, H.nut()[2]
        for _ in range(int(T_RELEASE / dt)):
            psi_c += 0.3 * H.square_err()
            yield in_jaw(psi_c)
            q = H.nut()[2]
            still = still + 1 if (abs(q - q_prev) < 0.02 * DEG and abs(H.square_err()) < NUT_RELEASED) else 0
            q_prev = q
            if still >= 4:
                break
        return psi_c

    def engage(psi: float, need: float):
        """Lift the jaw clear of the nut and the bolt, turn to the next stroke's start, square the faces to the
        flats and centre the throat on the axis above them, lower the jaw onto the nut.  Returns the hand yaw."""
        for attempt in range(RETRIES):
            pilot.trim, pilot.bias = pilot.trim + pilot.bias, np.zeros(3)   # the axial give is for the jaw on the nut
            zlim.update(lo=-NUT_TRIM_MAX, hi=NUT_TRIM_MAX)
            psi_h = H.yaw(psi)
            psi_s = plan(psi_h, need) + (0.0, 0.5, -0.5)[attempt] * DEG
            z_up = H.clear_z(JAW_SWING)
            psi = yield from lift(psi, z_up)
            yield from swing(psi, psi_s, max(z_up, float(H.tip()[2])))
            z_h = H.clear_z(JAW_HOVER)
            yield from move_z(psi_s, z_h, DROP_SPEED, xy=False)
            psi_s = yield from square_up(psi_s, z_h)
            off0["h"] = H.wrist_R().T @ (H.gp_hand() - H.tip())
            z_top = float(H.nut()[0][2]) + JAW_HOVER
            if float(H.tip()[2]) > z_top + 0.001:
                # down past the bolt's end, and square again just above the nut: on l9 seed 2 the faces reached the
                # nut 4.6 deg off the flats (past the jaw's play), sat on its corners and snapped on, turning it 5.8 deg
                # with the jaw 2.5 mm on the flats
                psi_s = yield from move_z(psi_s, z_top, DROP_SPEED, square=True)
                psi_s = yield from square_up(psi_s, z_top)
                off0["h"] = H.wrist_R().T @ (H.gp_hand() - H.tip())
            psi_s = yield from move_z(psi_s, H.on_z() + JAW_EASE, LOWER_SPEED, square=True)
            psi_s = yield from move_z(psi_s, H.on_z(), EASE_SPEED, square=True, z=True)
            still = 0
            for _ in range(int(T_ON_SETTLE / dt)):
                yield in_jaw(psi_s)
                still = still + 1 if abs(float(H.tip()[2]) - H.on_z()) < NUT_SETTLED else 0
                if still >= 4:
                    break
            t_z = float(pilot.trim[2])
            zlim.update(lo=t_z - NUT_Z_SPAN, hi=t_z + NUT_Z_SPAN)
            ok = H.depth() >= H.engaged and np.linalg.norm(H.off_axis()) < NUT_LOST
            if LOG:
                _log(env, f"engage {attempt}: depth {H.depth() * 1e3:.2f} mm, off "
                     f"{np.linalg.norm(H.off_axis()) * 1e3:.2f} mm, j7 {math.degrees(H.j7()):.0f}, nut "
                     f"{math.degrees(H.nut()[2]):.1f} deg, faces {math.degrees(H.square_err()):+.2f} deg, lead "
                     f"{math.degrees(psi_s - H.yaw(psi_s)):+.3f} deg -> {ok}")
            if ok:
                return psi_s
            psi = psi_s
        return psi

    def left(q: float) -> float:
        return (q if tighten else NUT_BACK_OFF - q) + STROKE_MARGIN

    # carry the jaw above the nut, the hand turned to the first stroke's start; then put it on
    psi_s = plan(psi, left(H.nut()[2]))
    j0 = H.tip()
    n = max(1, int(T_NUT_CARRY / dt))
    for k in range(n):
        u = smooth((k + 1) / n)
        top = H.nut()[0]
        jt = j0 + (np.array([top[0], top[1], H.clear_z(JAW_SWING + JAW_HIGH)]) - j0) * u
        psi_c = psi + (psi_s - psi) * u
        qc = H.quat(psi_c)
        yield pilot.action(jt + quat_to_mat(qc) @ off0["h"], qc, gap)
    psi = yield from engage(psi_s, left(H.nut()[2]))
    steady["e"] = tracking_error()
    phase, snug_t, hold_t, stroke_t, load_t = "turn", 0.0, 0.0, 0.0, 0.0
    for _ in range(int(env.horizon)):
        _, _, q, _ = H.nut()
        tau = H.torque()
        z_free = True
        if phase == "turn":
            load = float(np.linalg.norm(pilot.hand_force()))
            load_t = load_t + dt if load > NUT_LOAD_MAX else 0.0
            z_free = load < NUT_LOAD_N
            lost = np.linalg.norm(H.off_axis()) > NUT_LOST or H.depth() < H.engaged - 0.0005
            pressed = load_t >= NUT_LOAD_T
            if (q <= SEATED_Q) if tighten else (q >= NUT_BACK_OFF):
                if not tighten:
                    break
                phase = "snug"
                if LOG:
                    _log(env, f"seated: snug from {sign * tau * 1e3:.1f} mN m, lead {math.degrees(psi - H.yaw(psi)):+.3f}"
                         f" deg")
                psi = H.yaw(psi)         # from the hand's measured yaw: the stroke's lead would drive the jaw on
            elif -sign * H.j7() >= J7_SAFE or lost or pressed:
                # the stroke's end (or the jaw has come off, or bears on the nut): release, lift clear, turn back,
                # put the jaw back on
                _log(env, f"stroke end ({'lost' if lost else 'pressed' if pressed else 'joint 7'}): nut "
                     f"{math.degrees(q):.1f} deg, j7 {math.degrees(H.j7()):.0f}")
                psi = yield from release(psi)
                psi = yield from engage(psi, left(H.nut()[2]))
                steady["e"] = tracking_error()
                stroke_t, load_t = 0.0, 0.0
                continue
            else:
                rate = NUT_CREEP_RATE if (tighten and q < NUT_CREEP) else NUT_TURN_RATE
                rate *= min(1.0, max(0.25, (J7_SAFE + sign * H.j7()) / NUT_DECEL))
                stroke_t += dt
                if sign * tau < NUT_TAU_LIMIT:
                    psi += sign * rate * min(1.0, stroke_t / TURN_RAMP) * pace() * dt
        if phase == "snug":
            tight = -tau
            if tight < NUT_SNUG:
                psi += sign * NUT_SNUG_RATE * dt
            elif tight > NUT_SNUG_OVER * NUT_SNUG:
                psi -= sign * NUT_SNUG_RATE * dt
            snug_t += dt
            hold_t = hold_t + dt if tight >= 0.92 * NUT_SNUG else hold_t
            if LOG and int(round(snug_t / dt)) % 2 == 0:
                _log(env, f"snug: {tight * 1e3:6.1f} mN m, lead {math.degrees(psi - H.yaw(psi)):+.3f} deg, depth "
                     f"{H.depth() * 1e3:.2f} mm, nut {math.degrees(q):+.3f} deg")
            if hold_t >= NUT_SNUG_HOLD or snug_t >= NUT_SNUG_TIMEOUT:
                break
        yield in_jaw(psi, z=z_free)
    _log(env, f"done: nut {math.degrees(H.nut()[2]):.1f} deg, torque {H.torque() * 1e3:.1f} mN m")
    # the faces off the flats, the jaw lifted clear of the nut and the bolt, retreat along the handle, keep still
    psi = yield from release(psi)
    psi = yield from lift(psi, max(float(H.nut()[0][2]) + JAW_UP, H.clear_z(JAW_SWING)))
    d = H.gp_hand() - H.tip()
    d = np.array([d[0], d[1], 0.0]) / max(1e-9, float(np.linalg.norm(d[:2])))
    up = pilot.last_p
    away = up + d * NUT_RETREAT + Z * 0.030
    yield from glide(pilot, up, away, H.quat(psi), gap, T_RETREAT)
    yield from pilot.hold(away, H.quat(psi), gap, NUT_T_STILL)


def make_tool_env(name: str):
    """The task with the tool experts' controllers (``make_env`` with joint 7 free in the arm's IK)."""
    return make_env(name, arm=ARM)


def run(task: str, policy, doc: str, argv=None) -> int:
    """The experts' command line: ``[variant tokens...] [--seed N] [--episodes N] [--out DIR]``."""
    ap = argparse.ArgumentParser(description=doc.split("\n")[0])
    ap.add_argument("tokens", nargs="*", help="variant tokens")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/contactbench/experts"))
    a = ap.parse_args(argv)
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    name = "-".join([task, *a.tokens])
    env = make_tool_env(name)
    results = []
    for e in range(a.episodes):
        rec = {"step": None, "drift": 0.0, "on": 0.0, "off": 0.0, "static": 0.0, "held": 0.0, "free": 0.0,
               "pinched": 1.0, "robot": 0.0}

        def watch(env, obs, info, step):
            # the solver's state stays finite (Genesis raises on NaN constraint forces; this also catches poses)
            if rec["step"] is None and not (np.isfinite(np1(env.tool.entity.get_pos())).all()
                                             and np.isfinite(np1(env.robot.arm_ent.get_dofs_position())).all()):
                rec["step"] = step
            t = float(np1(env._t_ep)[0])
            if t < 0.1:              # the env has reset itself (at the episode's end): its trackers start over
                return
            rec["drift"] = max(rec["drift"], float(np1(env._drift)[0]))
            rec["on"] = max(rec["on"], float(np1(env._peak_tool_part)[0]))
            rec["off"] = max(rec["off"], float(np1(env._off_axis)[0]))
            rec["static"] = max(rec["static"], float(np1(env._tool_static)[0]))
            rec["held"] = float(np1(env._held_t)[0]) / t
            turn_t = float(np1(env._turn_t)[0])
            rec["free"] = float(np1(env._turn_free)[0])
            rec["pinched"] = float(np1(env._turn_pinched_t)[0]) / turn_t if turn_t > 0 else 1.0
            rec["robot"] = float(np1(env._robot_touch)[0])

        r = Episode(name, seed=a.seed + e, out=a.out).run(policy, env=env, on_step=watch)
        # the tool's measured behaviour over the episode (to its last step before the env's reset), with the verdict
        r.update({"tool_drift_max_mm": round(rec["drift"] * 1e3, 3), "tool_on_fastener_peak_N": round(rec["on"], 2),
                  "tool_off_axis_max_mm": round(rec["off"] * 1e3, 3),
                  "tool_on_static_part_peak_N": round(rec["static"], 3), "held_fraction": round(rec["held"], 4),
                  "turned_without_tool_deg": round(math.degrees(rec["free"]), 3),
                  "turning_pinched_fraction": round(rec["pinched"], 4), "robot_on_block_peak_N": round(rec["robot"], 3),
                  "non_finite_step": rec["step"]})
        if a.out:
            (a.out / f"{env.task_name}_seed{a.seed + e}.json").write_text(json.dumps(r, indent=2))
        results.append(r)
        print(json.dumps(r))
    print(f"{sum(r['success'] for r in results)}/{len(results)} succeeded")
    return 0
