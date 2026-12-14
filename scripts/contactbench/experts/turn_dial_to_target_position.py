"""Scripted expert for ``cb_turn_dial_to_target_position`` (ContactBench's expert for task 30,
appendix_tasks/turn_dial_to_target.py, on DexSuite's Franka + UMI).  The hand starts open around the knob's grip.

  close  close the pads on the grip at CLOSE_SPEED, the hand yielding along the closing axis so that it centres on
         the knob, then squeeze: the push-down dial lightly (SQUEEZE_TRY per pad), the others with the finger drive's
         cap (ramped up over T_SQUEEZE);
  try    (push-down) turn the wrist TRY_DEG counter-clockwise and back (a sine over T_TRY) without pressing: the
         cover's tooth and peg hold the knob, and the light pinch gives instead;
  press  (push-down) squeeze with the cap and servo the grasp point's height on the MEASURED knob press to
         PRESS_GOAL, between the gate clearing (3.0 mm) and the post stop (3.5 mm), through the turn and the trim,
         the arm's height lag trimmed out (below);
  turn   turn the wrist counter-clockwise about the MEASURED knob axis toward the target, at DIAL_RATE ramped up
         over DIAL_RAMP, paused while it leads the MEASURED knob angle by more than LAG_MAX (the pads slipping; a
         pause of T_SLIP is taken as slip, and the turn goes that much further; a pressed push-down knob that did not
         turn over the pause is stuck, below: the wrist turns back onto it, pressed to PRESS_UNSTICK, and goes on);
         the snap dial's turn does not pause, its lead past LAG_MAX is slip at once (below);
  trim   servo the wrist on the MEASURED knob angle (TRIM_GAIN per step, at most DIAL_TRIM past the target) until the
         knob has been within TRIM_TOL of the target for T_IN_TOL (at least T_TRIM_MIN, at most T_TRIM_MAX);
  unload (push-down) still squeezing, raise the hand at UNLOAD_RATE until the cover holds the knob up (the springs'
         push on the hand under F_UNLOAD), for T_UNLOAD at most;
  open   open the pads where they are, rise RETREAT and keep still.

The arm's IK leaves joint 7 free and works to a 0.05 mm position tolerance (``ARM``): with make_env's posture cost on
every joint it pulled joint 7 back toward its start and turned the hand with the shoulder and the elbow, millimetres
off its target, and with make_env's 0.5 mm tolerance the wrist's error built up over the turn's start and was taken
out at once, 40-65 N through the flat knob's pinch for one control step.  Every step the grasp point's measured
tracking error is still integrated into the pilot's trim (``_threads``), so the hand turns about the knob's axis
instead of pushing the knob sideways; the trim is held from the release on, so the hand comes to rest.

While the push-down knob is pressed, the trim takes the grasp point's height lag too, whatever the contact force
(``Dial.step``).  The arm sags under the springs' push (25 N): 0.6 mm at the turn's start, up to 2 mm once the turn is
at speed.  On the measured press alone the servo fell behind.  Once the knob had risen to the gate's underside (pressed
3.00 mm, where the gate clears), the error stayed at 0.25 mm and the command moved at most 1.5 mm/s.  The knob then rode
on the gate, and the flange's edges caught at the seams of the gate's 5 deg convex pieces (knob 6, 11 and 16 deg).  The
knob stuck there while the hand turned on, the flat bar levered the pads open, and the knob snapped on (measured,
push-flat-to135, seeds 100-244 with the expert before: 10 knobs stuck there, 3 of them failed and 7 passed over 40 N
at 10 ms; raw up to 428 N).  With the height trimmed, the sag stays under 0.5 mm and the knob clear of the gate.

Pressed past the gate, the knob still stuck at 113.5 deg on 3 of those seeds (2 failed, 1 passed at 84 N; seed 178
with the height trimmed: 154 N).  There one of the knob's contacts with the springs' plates (the flange's core on one
of a plate's six convex pieces) came out of the collision 30 deg off the vertical with 3185 N in it, which the plate's
slide and the knob's hinge hold, and the knob stayed jammed until the hand had wound up 24-40 deg: an artifact of the
pieces, not of the printed part.  The turn takes a pressed knob that does not turn as stuck (``Dial.turn``), turns
the wrist back onto it and presses it deeper (``Dial.unstick``): seed 178 came free within the hold, 27.8 N at 10 ms.

The snap dial's round knob slips under the pads over its detents' crests.  Paused there, the arm caught up while the
knob held, and the 10 ms peak came in the pause (to180, seeds 0-2 and 100-104, with the expert before: 37.1-38.6 N on
3 of the 8).  The snap dial's turn therefore does not pause: the lead past LAG_MAX is slip at once, and the wrist turns
on (``Dial.turn``).  On those seeds the peaks are then 18.3-35.7 N, and the episodes take 11.5-12.3 s instead of
13.4-17.2 s.  The peaks left come while the knob turns: the pads carry 20-40 N each of the knob's torque at 43 N of
squeeze, the vertical friction of the hand's tilt on the knob flips between about +-27 N a pad every 20-25 ms, and at
each flip one pad is off the knob for a physics step.  With a lighter squeeze, a stiffer closing axis, a tighter IK
rotation tolerance, no vertical give, or 20 or 45 deg/s, the largest was still 32.2-40.8 N (measured on those seeds).

    python scripts/contactbench/experts/turn_dial_to_target_position.py [variant tokens...] [--seed N]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from dexsuite.environments.single.contactbench.threads import DIAL_TRIM, OPEN_CLEAR  # noqa: E402
from scripts.contactbench.experts._common import Pilot, smooth  # noqa: E402
from scripts.contactbench.experts._threads import (  # noqa: E402
    BLEED, F_BLEED, F_FREEZE, F_LIGHT, GIVE_C, KI, LAG_SLOW, LAG_STOP, PACE_MIN, TRIM_MAX, TRIM_STEP, Z, Hand, run)

DEG = math.pi / 180
ARM = {"posture_cost": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0],   # the arm IK's posture cost per joint: joint 7 free
                                                               # (the tool experts' _tools.ARM) ...
       "pos_tol": 5e-5}                                        # ... and its position tolerance (m; make_env's 0.5 mm)
# The IK stops once the wrist is within pos_tol of its target.  At 0.5 mm the wrist's error built up over the turn's
# start and was then taken out at once, tilting the hand about the pads stuck on the knob: 40-65 N through the pinch
# for one control step (measured: flat knob, seeds 0-2, 0.5 s into the turn), under 10 N at 0.05 mm.  A tighter
# rotation tolerance (0.1 mrad) did not help and made the round snap dial's peak worse (measured).
SQUEEZE_TRY = 4.0              # N per pad, the light pinch of the unpressed try (ContactBench SQUEEZE_TRY)
SQUEEZE_OVER = 1.5             # the full squeeze: the fingers' target this x the drive's cap inside the touch, so the
                               # drive pushes with its cap (ContactBench: the flat bar turns by form closure, the cap
                               # is its torque capacity; the round grip by friction)
CLOSE_SPEED = 0.02             # m/s of gap, closing onto the grip
T_SQUEEZE = 0.5                # s squeezing before the next phase, the full squeeze ramped up over it
TRY_DEG, T_TRY, T_TRY_REST = 12.0 * DEG, 1.2, 0.3   # the unpressed try (ContactBench's)
PRESS_GOAL = 3.25e-3           # m, the knob pressed (ContactBench PRESS_GOAL)
PRESS_GAIN = 0.3               # per control step on the press error
PRESS_RATE = 1.5e-4            # m per control step, the press command's change at most (3 mm/s; with the arm's height
                               # lag trimmed out the hand keeps up with the command, and at 4 mm/s the press ran at
                               # 4.7 mm/s and the round knob's peak rose from 33.7 to 34.8 N, measured on seed 0)
PRESS_CMD_MAX = PRESS_GOAL + 3.0e-3   # m, the press command at most (ContactBench)
PRESS_SLACK = 1.5e-4           # m: pressed once within this of the goal, after T_PRESS (at most 3 x T_PRESS)
T_PRESS = 1.2
DIAL_RATE = 30.0 * DEG         # rad/s, the turn's rate at most (ContactBench: 45 deg/s) ...
DIAL_RAMP = 1.0                # s ... ramped up from rest over this: the pinch's friction holds the hand on the knob,
                               # and the arm's wind-up against the brake or the detent pushes the hand sideways and
                               # down as it builds (measured, flat knob at 40 deg/s after 0.3 s: 78-116 N on the hand)
LAG_MAX = 8.0 * DEG            # the turn pauses while the wrist leads the knob by more than this (ContactBench) ...
T_SLIP = 0.5                   # s ... for at most this: the pads slipped on the knob and hold it again, and the turn
                               # goes on that much further (the snap dial's turn does not pause: the module docstring)
                               # ...
STUCK_PRESS = 3.1e-3           # m: ... but a push-down knob pressed past this (the gate clear) ...
STUCK_TURN = 0.5 * DEG         # ... that turned less than this over the pause is stuck (the module docstring) ...
PRESS_UNSTICK = 3.45e-3        # m ... and is pressed this far while the wrist turns back onto it over T_UNSTICK and
T_UNSTICK = 0.3                # s holds there as long (measured, push-flat-to135 seed 178: pressed 3.05 mm instead it
                               # came free too; with the wrist alone turned back it stuck again at the same angle four
                               # times) ...
N_UNSTICK = 6                  # ... at most this often a turn
TRIM_GAIN = 0.2                # per control step on the knob's angle error (ContactBench EXPERT_TRIM_GAIN)
TRIM_TOL, T_IN_TOL = 0.5 * DEG, 0.2   # ContactBench's
T_TRIM_MIN, T_TRIM_MAX = 0.3, 2.5
T_OPEN, RETREAT, T_RISE = 0.5, 0.060, 1.2   # ContactBench's
T_STILL = 4.0                  # s kept still at the end (the verdict needs 1 s still; joint 7 free, the arm settles
                               # on its other joints' posture for up to 2 s after the rise, measured)
UNLOAD_RATE = 3.0e-4           # m/s, (push-down) the hand's rise before the release, still squeezing, until ...
F_UNLOAD = 12.0                # N ... the springs' push on it is under this (the cover carries the rest), ...
T_UNLOAD = 3.0                 # s ... or for this at most.  Let go pressed 3.25 mm, the knob shot up in one physics
                               # step, bounced off the cover and struck the pad still on it (measured, flat knob to180
                               # seed 2: 196 N for one physics step, 39 N at 10 ms).  Once the cover holds the knob,
                               # the push falls by about 400 N per mm the hand rises (the pinched flat bar; measured at
                               # 2 mm/s: 24 to -31 N in one control step)
GIVE = 1.5e-6                  # m/N per step: the admittance across the closing axis and along the knob's axis; the
                               # squeezed knob holds the hand at about 200 N/mm there (measured: at 1e-5 the force
                               # flipped between +-130 N every step)


class Dial:
    """Turn the pinched knob to the task's target (module docstring).  The grasp target is the knob's axis at the
    height ``z`` less the press command; the hand points down with its closing axis at the yaw ``psi``."""

    def __init__(self, env, pilot: Pilot):
        self.env, self.pilot = env, pilot
        self.H = H = Hand(env, pilot)
        self.dt = env.control_dt
        # as in _threads: the pad thickness measured from the pads' collision vertices at any yaw
        pilot.pad_t = env.pad_t
        pilot.max_gap = 2 * pilot.q_max + pilot.q_c - pilot.pad_t
        self.axis = np.asarray(env.knob_axis()[0], float)
        self.psi0 = self.psi = H.yaw()
        self.z = float(pilot.grasp_now()[2])
        self.gap = pilot.gap_now()
        self.f_sq: float | None = None         # N per pad squeezing the knob (None: the gap command is held)
        self.press_cmd, self.pressing = 0.0, False
        self.press_goal = PRESS_GOAL           # (push-down) the press servo's goal
        self.unloading = False                 # (push-down) the hand rises before the release: no press servo
        self.q0 = 0.0                          # the knob's angle when the turn starts
        self.hold_trim = False                 # from the release on: the trim is held
        self.trim_ok = pilot.trim.copy()       # the trim at the last light contact

    # ── measured ──
    def angle(self) -> float:
        return float(self.env.knob_angle()[0])

    def pressed(self) -> float:
        return float(self.env.knob_press()[0])

    def closing(self) -> np.ndarray:
        return np.array([math.cos(self.psi), math.sin(self.psi), 0.0])

    def lag(self) -> np.ndarray:
        """The hand's grasp point less the grasp target (m, world)."""
        return self.H.grasp() - (self.pilot.last_p + self.pilot.bias)

    def pace(self) -> float:
        """The turn's rate factor: 1 with the grasp point's sideways tracking error under LAG_SLOW, PACE_MIN past
        LAG_STOP."""
        lag = float(np.linalg.norm(self.lag()[:2]))
        return min(1.0, max(PACE_MIN, (LAG_STOP - lag) / (LAG_STOP - LAG_SLOW)))

    # ── one control step ──
    def step(self, gap: float | None = None):
        """The action for the current command; then the press servo (while pressing), the grasp point's tracking
        error into the pilot's trim (TRIM_STEP a step at most; none from the release on), the hand yielding while it
        touches the knob (along and across the closing axis, and along the axis unless it presses: the knob turns in
        place, so any other force on the hand is the arm pushing it), and the squeeze's gap command set inside the
        measured gap (the UMI's pads are soft).  As in ``_threads``, the trim stops under a firm contact and returns
        to its value at the last light contact under a hard one: the pinched knob, not the IK, then holds the hand
        off its target, and the trim would wind up.  The height while pressing is the exception, taken whatever the
        contact: the pressed knob moves with the hand on its springs, and the press servo sets the press on top."""
        pil = self.pilot
        target = np.r_[self.axis, self.z - self.press_cmd]
        yield pil.action(target, self.H.quat(self.psi), self.gap if gap is None else gap)
        if self.pressing and not self.unloading:
            err = self.press_goal - self.pressed()
            self.press_cmd = float(np.clip(self.press_cmd + np.clip(PRESS_GAIN * err, -PRESS_RATE, PRESS_RATE), 0.0,
                                           PRESS_CMD_MAX))
        f = pil.hand_force()
        f = float(np.linalg.norm(f - Z * float(f @ Z) if self.pressing else f))     # pressing: the springs' push
        if f < F_LIGHT:
            self.trim_ok = pil.trim.copy()
        if self.hold_trim:
            pass
        elif f >= F_BLEED:
            pil.trim = pil.trim + BLEED * (self.trim_ok - pil.trim)
        elif f < F_FREEZE:
            e = KI * self.lag()
            if self.pressing:
                e[2] = 0.0
            n = float(np.linalg.norm(e))
            if n > TRIM_STEP:
                e *= TRIM_STEP / n
            pil.trim = pil.trim - e
            n = float(np.linalg.norm(pil.trim))
            if n > TRIM_MAX:
                pil.trim *= TRIM_MAX / n
        if self.pressing and not self.hold_trim:
            # the height lag, whatever the contact (the module docstring's press); a bleed keeps it
            pil.trim[2] -= float(np.clip(KI * self.lag()[2], -TRIM_STEP, TRIM_STEP))
            self.trim_ok[2] = pil.trim[2]
            n = float(np.linalg.norm(pil.trim))
            if n > TRIM_MAX:
                pil.trim *= TRIM_MAX / n
        if max(pil.pad_forces()) > 0.5:
            c = self.closing()
            dirs = [c, np.cross(Z, c)] + ([] if self.pressing else [Z])
            pil.give(dirs, gain=[GIVE_C] + [GIVE] * (len(dirs) - 1))
        if gap is None and self.f_sq is not None:
            self.gap = pil.squeeze_gap(self.f_sq, pil.gap_now())

    # ── phases ──
    def close(self):
        """Close the pads at CLOSE_SPEED until both touch the grip, then squeeze for T_SQUEEZE: lightly (push-down,
        SQUEEZE_TRY), or ramped up to the finger drive's cap."""
        pil, dt = self.pilot, self.dt
        g = pil.gap_now()
        for _ in range(int(g / CLOSE_SPEED / dt) + 1):
            if min(pil.pad_forces()) > 0.5:
                break
            g = max(0.0, g - CLOSE_SPEED * dt)
            yield from self.step(g)
        n = int(T_SQUEEZE / dt)
        cap = SQUEEZE_TRY if self.env.kind == "push" else SQUEEZE_OVER * self.env.GRIP_FORCE
        for k in range(n):
            self.f_sq = cap if self.env.kind == "push" else cap * smooth((k + 1) / n)
            self.gap = pil.squeeze_gap(self.f_sq, pil.gap_now())
            yield from self.step()

    def try_unpressed(self):
        """(push-down) Turn the wrist TRY_DEG counter-clockwise and back without pressing."""
        n = int(T_TRY / self.dt)
        for k in range(n):
            self.psi = self.psi0 + TRY_DEG * math.sin(math.pi * (k + 1) / n)
            yield from self.step()
        for _ in range(int(T_TRY_REST / self.dt)):
            yield from self.step()

    def press(self):
        """(push-down) Squeeze with the cap and press the knob to PRESS_GOAL (servoed on the measured press)."""
        self.f_sq = SQUEEZE_OVER * self.env.GRIP_FORCE
        self.pressing = True
        t = 0.0
        while t < 3 * T_PRESS and not (t >= T_PRESS and self.pressed() >= PRESS_GOAL - PRESS_SLACK):
            t += self.dt
            yield from self.step()

    def turn(self):
        """Turn the wrist counter-clockwise toward the target at DIAL_RATE (ramped up over DIAL_RAMP, slower while the
        arm falls behind), paused while it leads the knob by more than LAG_MAX; a pause that lasts T_SLIP is slip
        (the knob held again where the pads slipped to), and the turn goes on that much further.  A push-down knob
        pressed past STUCK_PRESS that turned less than STUCK_TURN over the pause is stuck instead, and is unstuck
        (``unstick``), at most N_UNSTICK times.  The snap dial's turn does not pause: the lead past LAG_MAX is slip at
        once (the module docstring)."""
        self.q0 = self.angle()
        goal, yaw, t, slip, paused = self.env.target - self.q0, self.psi - self.psi0, 0.0, 0.0, 0.0
        q_pause, unstuck = self.q0, 0
        while yaw < goal + slip:
            t += self.dt
            lead = yaw - (self.angle() - self.q0) - slip
            if self.env.kind == "snap":
                slip = max(slip, yaw - (self.angle() - self.q0) - LAG_MAX)
            if lead < LAG_MAX or self.env.kind == "snap":
                paused = 0.0
                yaw = min(goal + slip, yaw + DIAL_RATE * min(1.0, t / DIAL_RAMP) * self.pace() * self.dt)
            else:
                if paused == 0.0:
                    q_pause = self.angle()
                paused += self.dt
                if paused >= T_SLIP:
                    if (self.env.kind == "push" and unstuck < N_UNSTICK and self.pressed() > STUCK_PRESS
                            and abs(self.angle() - q_pause) < STUCK_TURN):
                        unstuck += 1
                        yaw = yield from self.unstick(yaw - lead)
                        paused = 0.0
                        continue
                    slip, paused = slip + lead, 0.0
            self.psi = self.psi0 + yaw
            yield from self.step()

    def unstick(self, yaw: float):
        """(push-down) Turn the wrist back onto the stuck knob (the turn's ``yaw``: no lead) over T_UNSTICK and hold
        there as long, the knob pressed to PRESS_UNSTICK; then the press goal is PRESS_GOAL again.  Returns ``yaw``."""
        y0, n = self.psi - self.psi0, max(1, int(T_UNSTICK / self.dt))
        self.press_goal = PRESS_UNSTICK
        for k in range(n):
            self.psi = self.psi0 + y0 + (yaw - y0) * smooth((k + 1) / n)
            yield from self.step()
        for _ in range(n):
            yield from self.step()
        self.press_goal = PRESS_GOAL
        return yaw

    def trim(self):
        """Servo the wrist on the measured knob angle until it has held within TRIM_TOL of the target for T_IN_TOL."""
        base, trim, t, held = self.psi, 0.0, 0.0, 0.0
        while t < T_TRIM_MAX and not (t >= T_TRIM_MIN and held >= T_IN_TOL):
            t += self.dt
            err = self.env.target - self.angle()
            trim = float(np.clip(trim + TRIM_GAIN * err, -DIAL_TRIM, DIAL_TRIM))
            self.psi = base + trim
            yield from self.step()
            held = held + self.dt if abs(self.env.target - self.angle()) < TRIM_TOL else 0.0

    def unload(self):
        """(push-down) Still squeezing, raise the hand at UNLOAD_RATE until the springs' push on it is under F_UNLOAD,
        for T_UNLOAD at most: the cover then holds the knob up, and the knob does not spring up as the pads open.  The
        height lag still goes into the trim (the arm's sag drifts by up to 0.2 mm/s here, measured); the push is read
        every control step, so the trim adds at most half a step's rise once the cover holds the knob."""
        self.unloading = True
        for _ in range(int(T_UNLOAD / self.dt)):
            if float(self.pilot.hand_force() @ Z) < F_UNLOAD:
                break
            self.press_cmd -= UNLOAD_RATE * self.dt
            yield from self.step()

    def release(self):
        """Open the pads OPEN_CLEAR per side where they are (over T_OPEN), rise RETREAT and keep still."""
        pil, dt = self.pilot, self.dt
        self.z, self.press_cmd, self.pressing, self.f_sq = self.z - self.press_cmd, 0.0, False, None
        self.hold_trim = True
        held = pil.gap_now()
        g_open = min(held + 2 * OPEN_CLEAR, pil.max_gap)
        n = max(1, int(T_OPEN / dt))
        for k in range(n):
            yield from self.step(held + (g_open - held) * smooth((k + 1) / n))
        z0, n = self.z, max(1, int(T_RISE / dt))
        for k in range(n):
            self.z = z0 + RETREAT * smooth((k + 1) / n)
            yield from self.step(g_open)
        for _ in range(int(T_STILL / dt)):
            yield from self.step(g_open)

    def run(self):
        yield from self.close()
        if self.env.kind == "push":
            yield from self.try_unpressed()
            yield from self.press()
        yield from self.turn()
        yield from self.trim()
        if self.env.kind == "push":
            yield from self.unload()
        yield from self.release()


def policy(env, pilot: Pilot):
    yield from Dial(env, pilot).run()


def main(argv=None) -> int:
    return run("cb_turn_dial_to_target_position", policy, __doc__, argv, arm=ARM)


if __name__ == "__main__":
    raise SystemExit(main())
