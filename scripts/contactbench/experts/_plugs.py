"""Shared moves of the scripted experts for the plug tasks (``cb_plug_in_charger``, ``cb_plug_in_usb``,
``cb_plug_in_ethernet``): the plug starts pinched in the hand above its socket.

ContactBench's experts insert in steps, each closed on the measured state, and so do these:

* **align**: the plug's measured pose is servoed onto its approach pose over the socket, the wrist turned so that
  the plug's own axes, as it sits in the pinch, match the seat's;
* **enter**: the plug goes in along the socket's axis while the socket only guides it (the blades in their slots,
  the USB plug in its mouth, the Ethernet nose in its port), until the socket resists;
* **raise_grip** (the charger): at the entry of the outlet's pads the hand unloads the block, opens a little and
  moves up it before it closes again, so that the block can creep further into the hand through the pads' entry;
* **push**: the hand pushes the plug home on the pinch with admittance on the measured wrist force.  The force
  reference rises while the plug does not move and stays a little above the measured force while it does; the arm
  yields sideways (``Pilot.give``) and the wrist turns so that the plug's measured axes stay on the seat's.  The
  squeeze follows the force: a pad holds about PINCH_SHARE x its friction along one tangent per N of squeeze
  (Genesis's no-slip pass; the task base's docstring, "Gripper."), and the hand squeezes GRIP_SAFETY times what
  the push needs;
* **regrip**, when the plug creeps into the hand all the same: the hand backs off until the socket holds the plug
  unloaded, opens a little, moves back by what the plug crept and closes on it again, then pushes on;
* **press_home** (the Ethernet plug, charger blocks 2 to 4, the USB sticks): the hand lets go
  with the plug in the socket, closes its fingers over the plug and presses its back home, moving sideways so that
  the plug's measured axis stays on the socket's (``push(square=...)`` does the same on the pinch);
* **hold_force** (the USB stick, the Ethernet plug): the robot's own test of the seated plug, as ContactBench's
  experts make it before they let go: the hand holds it lightly until it is still, then pushes it in (or pulls
  it out) with admittance on the measured wrist force;
* **release** (after a push on the pinch): the hand opens slowly (the charger: still pressing the seated plug, less
  as the squeeze goes; otherwise after backing off until it rests unloaded), lifts ContactBench's 6 cm and stands
  still (for the evaluator's push, on the charger).
"""

from __future__ import annotations

import numpy as np

from scripts.contactbench.experts._common import Pilot, mat_to_quat, np1, quat_inv, quat_mul, quat_to_mat, smooth

MM = 1e-3
SQUEEZE_N = 10.0           # N per finger while carrying (the reset's squeeze) and after a regrip
SQUEEZE_MAX = 38.0         # N per finger, under the tasks' 40 N grip-force cap
PINCH_SHARE = 0.6          # the share of a pad's mu that the no-slip pass holds along one tangent (the task base:
                           # 26.0 N on 31.9 N measured at the slip)
GRIP_SAFETY = 8.0          # the squeeze carries this many times the push.  In the air a pinch of 38 N per finger held
                           # block 1 under 40 N along its axis without creeping, but with the plug in its socket it
                           # crept about 0.1 mm/s per N of push at a third of that capacity (the pads are soft and the
                           # no-slip pass shares its iterations with the socket's contacts)
OPEN_EXTRA = 0.012         # m of gap past the plug's width when letting go
REGRIP_OPEN = 0.001        # m of gap past the plug's width while the hand moves along it to regrip
RAISE_OPEN = 0.0006        # m, the same while the hand moves up the plug at the socket's entry (a closer cage: block 3,
                           # whose centre of mass is 2.65 mm off its blades' axis, fell over in the 1 mm one)
TIP_CLEAR = 0.008          # m, the fingertips above the plug's top before they close over it
TOUCH_N = 1.0              # N along the axis: the closed fingertips are on the plug's back
TOP_GAIN = 0.2             # per control step, the sideways servo that keeps a pressed plug square
TOP_STEP = 0.1e-3          # m per control step, the most the hand moves sideways for it (2 mm/s)
SQUARE_RAD = np.radians(2.0)   # a pressed plug tilted more than this is first pressed upright, with at most RIGHT_N
RIGHT_N = 10.0             # N (pressed home tilted, a toppled charger block 3 took 50 to 60 N and stood 3 deg off)
PUSH_START_N = 3.0         # N, the push reference when a push starts
PUSH_RAMP = 25.0           # N/s, the push reference's rise while the plug does not move
TURN_RATE = 0.10           # rad/s, the fastest the wrist turns to keep the plug's axes on the seat's while pushing
PUSH_LEAD_N = 6.0          # N, the push reference above the measured force while the plug moves
PUSH_GAIN = 4e-5           # m/N per control step, the admittance along the axis
PUSH_SPEED = 5.0 * MM      # m/s, the fastest the hand target advances
SEAT_SPEED = 1.5 * MM      # m/s, the same within SEAT_ZONE of the seat
SEAT_ZONE = 1.5 * MM
BACK_SPEED = 2.0 * MM      # m/s, the fastest the hand target backs off
LAT_GAIN = 1e-5            # m/N per control step, sideways (zero force wanted)
MOVING_M = 0.25 * MM       # depth gained over 5 control steps that counts as moving
STALL_S = 1.0              # s at the push's force cap without motion: stalled
SEAT_HOLD_N = 5.0          # N held on the seated plug before the hand lets go
SEAT_HOLD_S = 0.3          # s
REGRIPS = 10               # regrips before the push gives up
RETREAT = 0.060            # m, ContactBench's 6 cm retreat
STAND_S = 8.0              # s the hand then stands still for the evaluator's test, which starts once the robot
                           # has been clear and still and the part at rest for 0.5 s, and takes 1.8 s (a block
                           # settling 0.1 deg after the press left it 2.1 s of 4)
UNLOAD_GAIN = 2e-4         # m/N per control step, backing the hand off the plug before letting go
UNLOAD_SPEED = 4.0 * MM    # m/s, the fastest it backs off
UNLOADED_N = 0.1           # N along the axis: the plug rests in the socket unloaded
HOLD_RATE = 10.0           # N/s, the fastest the reference of a held force moves (hold_force)
STILL_M = 0.01 * MM        # m: a held plug that has stayed within this of one place for STILL_S is still (the
STILL_S = 0.6              # env notes where a part rests once it has stayed within 0.02 mm for 0.5 s)


def pose(entity):
    """(p, R): an entity's measured body pose (world)."""
    return np1(entity.get_pos()), quat_to_mat(np1(entity.get_quat()))


def turn_toward(q0, q1, max_rad: float) -> np.ndarray:
    """The wxyz quaternion q0 turned toward q1 by at most ``max_rad``."""
    d = quat_mul(np.asarray(q1, float), quat_inv(np.asarray(q0, float)))
    d = d if d[0] >= 0 else -d
    ang = 2.0 * float(np.arccos(min(1.0, d[0])))
    if ang <= max_rad:
        return np.asarray(q1, float)
    axis = d[1:] / max(1e-12, float(np.linalg.norm(d[1:])))
    h = 0.5 * max_rad
    return quat_mul(np.concatenate([[np.cos(h)], np.sin(h) * axis]), np.asarray(q0, float))


def grip_for(pilot: Pilot, part, p_t, R_t):
    """(grasp target, wrist quat) that put ``part``'s body at (p_t, R_t) (world) for the grip as it is now: the
    part's measured pose in the measured wrist frame."""
    p_w, q_w = pilot._wrist()
    R_w = quat_to_mat(q_w)
    p_b, R_b = pose(part)
    R_wb, p_wb = R_w.T @ R_b, R_w.T @ (p_b - p_w)
    R_wt = np.asarray(R_t) @ R_wb.T
    return np.asarray(p_t) - R_wt @ p_wb + R_wt @ pilot.grasp_w, mat_to_quat(R_wt)


class PlugExpert:
    """The held plug and its socket as the expert measures them, and the expert's moves (generators)."""

    def __init__(self, env, pilot: Pilot):
        self.env, self.pilot = env, pilot
        self.dt = env.control_dt
        self.plug, self.sock = env.held.entity, env.socket.entity
        self.corr = np.zeros(3)          # the align servo's integral on the grasp target (world)
        self.width = pilot.gap_now()     # the pads' gap on the plug at the start
        self.gap = pilot.squeeze_gap(SQUEEZE_N, self.width)
        self.pinch = PINCH_SHARE * float(getattr(env, "PAD_MU", None) or 1.0)
        self.hold, self.q = pilot.grasp_now(), pilot.last_q
        self.across0 = self.across()     # the plug's offset across the pads at the start

    # ── measured state ──
    def socket(self):
        return pose(self.sock)

    def plug_pose(self):
        return pose(self.plug)

    def up(self) -> np.ndarray:
        """The direction out of the socket (world)."""
        _, R = self.socket()
        return -(R @ self.env.insert_local)

    def depth_left(self) -> float:
        return float(np1(self.env.depth_left())[0])

    def axial_force(self) -> float:
        """The wrist force along the socket's axis, positive when the plug or the socket pushes the hand out."""
        return float(self.pilot.hand_force() @ self.up())

    def in_hand(self) -> float:
        """The plug's position along the socket's axis relative to the pads (m; grows as it creeps into the hand)."""
        return float((self.plug_pose()[0] - self.pilot.grasp_now()) @ self.up())

    def seat_pose(self, h: float):
        """(p, R): the plug's body pose h out of its seat along the socket's axis (world)."""
        p_s, R_s = self.socket()
        return p_s + R_s @ (self.env.seat_p - h * self.env.insert_local), R_s @ self.env.seat_R

    def grip_target(self, h: float):
        """(grasp target, wrist quat) that put the plug at seat_pose(h) (grip_for)."""
        return grip_for(self.pilot, self.plug, *self.seat_pose(h))

    def error(self, h: float) -> np.ndarray:
        """The plug's position error to seat_pose(h) (target - measured, world)."""
        return self.seat_pose(h)[0] - self.plug_pose()[0]

    def lateral(self, e: np.ndarray) -> np.ndarray:
        u = self.up()
        return e - u * float(e @ u)

    def squeeze_for(self, f_axial: float) -> float:
        """The gap command whose squeeze carries ``f_axial`` (N) along the axis GRIP_SAFETY times over."""
        n = float(np.clip(GRIP_SAFETY * f_axial / (2.0 * self.pinch), SQUEEZE_N, SQUEEZE_MAX))
        return self.pilot.squeeze_gap(n, self.width)

    # ── moves ──
    def carry(self, h: float, seconds: float):
        """From the start to the plug h out of its seat."""
        g, q = self.grip_target(h)
        yield from self.pilot.move(self.pilot.grasp_now(), g, q, self.gap, seconds)

    def align(self, h: float, tol: float, seconds: float = 2.0, gain: float = 0.3):
        """Servo the measured plug onto seat_pose(h) until it is within tol for 4 control steps."""
        ok = 0
        for _ in range(int(seconds / self.dt)):
            g, q = self.grip_target(h)
            e = self.error(h)
            self.corr += gain * e
            yield self.pilot.action(g + self.corr, q, self.gap)
            ok = ok + 1 if np.linalg.norm(e) < tol else 0
            if ok >= 4:
                return

    def descend(self, h0: float, h1: float, seconds: float, gain: float = 0.2):
        """Lower the plug from h0 to h1 out of its seat, the sideways servo running."""
        n = max(1, int(seconds / self.dt))
        for k in range(n):
            h = h0 + (h1 - h0) * smooth((k + 1) / n)
            g, q = self.grip_target(h)
            self.corr += gain * self.lateral(self.error(h))
            yield self.pilot.action(g + self.corr, q, self.gap)

    def enter(self, h0: float, speed: float, guided_at: float, stall_n: float, slip: float, until: float):
        """Push the plug in along the socket's axis on the pinch from h0 out of its seat at ``speed``: the sideways
        servo runs until the plug is ``guided_at`` out of its seat (in the socket's mouth), then the socket guides
        it.  Stops when the socket resists (the axial force above ``stall_n``, or the hand ``slip`` ahead of the
        plug) or the plug is ``until`` out of its seat.  Leaves the grasp target in ``self.hold``."""
        g0, q = self.grip_target(h0)
        base = g0 + self.corr
        u = self.up()
        h = h0
        for _ in range(int(10.0 / self.dt)):
            d = self.depth_left()
            if d > guided_at:
                self.corr += 0.2 * self.lateral(self.error(d))
                base = g0 + self.corr
            h = max(h - speed * self.dt, d - slip - 0.3 * MM)
            self.hold, self.q = base - u * (h0 - h), q
            yield self.pilot.action(self.hold, q, self.gap)
            if self.axial_force() > stall_n or h < d - slip or d <= until:
                return

    def seated(self, seated: float) -> bool:
        """The plug is within ``seated`` of its seat, on the seat's axis and upright (the task's own limits)."""
        lat, tilt = (float(np1(v)[0]) for v in self.env.seat_error())
        return self.depth_left() <= seated and lat <= self.env.LATERAL_M and tilt <= self.env.TILT_RAD

    def push(self, seated: float, f_max: float, slip: float = np.inf, seconds: float = 20.0, press=None,
             until: float = -np.inf, ramp: float = PUSH_RAMP, turn: bool = True, give: bool = True,
             seat_n: float = SEAT_HOLD_N, square=None):
        """Push the plug toward its seat from the grasp target ``self.hold``, with admittance along the socket's
        axis: the force reference rises at ``ramp`` while the plug does not move (up to ``f_max``) and stays
        PUSH_LEAD_N above the measured force while it does.  On the pinch (``press`` None) the arm yields sideways
        (``give``), the wrist turns (``turn``, at most TURN_RATE) so that the plug's measured axes stay on the seat's,
        and the squeeze follows the force; ``square`` = the grasp point's distance from the plug's nose (m): the hand
        also moves sideways so that the plug's measured axis stays on the seat's.  ``press`` = the pressed point's
        distance from the plug's nose (m): the closed fingertips press the plug's back, and the hand moves sideways
        so that the plug's measured axis stays on the seat's (the plug square in the socket).  Returns "seated"
        (seated() for SEAT_HOLD_S, ``seat_n`` on it), "through" (the plug ``until`` or less out of its seat),
        "slipped" (the plug crept ``slip`` into the hand), "stalled" (STALL_S at ``f_max`` without moving) or
        "timeout"."""
        pilot, u = self.pilot, self.up()
        side = [d for d in self.socket()[1].T if abs(float(d @ u)) < 0.5]
        f_ref, hist, held, stuck = PUSH_START_N, [], 0, 0
        s0 = self.in_hand()
        for _ in range(int(seconds / self.dt)):
            d = self.depth_left()
            f_ax = self.axial_force()
            hist.append(d)
            moving = len(hist) > 5 and hist[-6] - d > MOVING_M
            if self.seated(seated):
                f_ref, held = seat_n, held + 1
            elif moving:
                f_ref, stuck, held = min(f_ref, f_ax + PUSH_LEAD_N), 0, 0
            else:
                f_ref, held = min(f_max, f_ref + ramp * self.dt), 0
                stuck = stuck + 1 if f_ref >= f_max else 0
            if press is not None and float(np1(self.env.seat_error()[1])[0]) > SQUARE_RAD:
                f_ref = min(f_ref, RIGHT_N)
            v_max = (SEAT_SPEED if d < SEAT_ZONE else PUSH_SPEED) * self.dt
            self.hold = self.hold - u * float(np.clip(PUSH_GAIN * (f_ref - f_ax), -BACK_SPEED * self.dt, v_max))
            if press is None:
                if give:
                    pilot.give(side, gain=LAT_GAIN)
                if turn:
                    self.q = turn_toward(self.q, self.grip_target(max(d, 0.0))[1], TURN_RATE * self.dt)
                self.gap = self.squeeze_for(max(f_ax, f_ref))
            lever = press if press is not None else square
            if lever is not None:
                # the pressed (or pinched) point moves sideways by the plug's measured tilt times its lever about
                # the nose
                e = -lever * self.lateral(self.plug_pose()[1] @ self.env.seat_R.T @ -self.env.insert_local)
                step = TOP_GAIN * e
                self.hold = self.hold + step * min(1.0, TOP_STEP / max(1e-12, float(np.linalg.norm(step))))
            yield pilot.action(self.hold, self.q, self.gap)
            if held >= int(SEAT_HOLD_S / self.dt):
                return "seated"
            if self.depth_left() <= until:
                return "through"
            if self.in_hand() - s0 > slip:
                return "slipped"
            if stuck >= int(STALL_S / self.dt):
                return "stalled"
        return "timeout"

    def hold_force(self, f_n: float, seconds: float, rate: float = HOLD_RATE, still: bool = False):
        """Hold the hand on the seated plug, pinched or pressing its back, with the axial force ``f_n`` (N, as
        axial_force(): positive presses the plug into the socket, negative pulls it out) for ``seconds``, the force
        reference moving there at ``rate``: admittance along the socket's axis, as push().  ``still``: stop
        sooner, once the reference is at ``f_n`` and the measured plug has been still (STILL_M for STILL_S)."""
        u = self.up()
        f_ref = self.axial_force()
        p0, n_still = self.plug_pose()[0], 0
        for _ in range(int(seconds / self.dt)):
            f_ref += float(np.clip(f_n - f_ref, -rate * self.dt, rate * self.dt))
            step = PUSH_GAIN * (f_ref - self.axial_force())
            self.hold = self.hold - u * float(np.clip(step, -BACK_SPEED * self.dt, SEAT_SPEED * self.dt))
            yield self.pilot.action(self.hold, self.q, self.gap)
            p = self.plug_pose()[0]
            if float(np.linalg.norm(p - p0)) > STILL_M:
                p0, n_still = p, 0
            elif f_ref == f_n:
                n_still += 1
            if still and n_still >= int(STILL_S / self.dt):
                return

    def unload(self, seconds: float = 1.5, keep_n: float = 0.0):
        """Back the hand off along the socket's axis until the plug rests in the socket unloaded (the measured axial
        force near zero), so that opening the pads releases no preload into it; with ``keep_n``, until the hand
        presses the plug with that force (N)."""
        u = self.up()
        ok = 0
        for _ in range(int(seconds / self.dt)):
            f = self.axial_force() - keep_n
            self.hold = self.hold + u * float(np.clip(UNLOAD_GAIN * f, -0.5 * MM * self.dt, UNLOAD_SPEED * self.dt))
            yield self.pilot.action(self.hold, self.q, self.gap)
            ok = ok + 1 if abs(f) < UNLOADED_N else 0
            if ok >= 5:
                return

    def open_to(self, gap: float, seconds: float):
        """Open the pads to ``gap`` at the hand's pose, slowly enough that neither pad drags the plug."""
        n = max(1, int(seconds / self.dt))
        g0 = self.gap
        for k in range(n):
            self.gap = g0 + (gap - g0) * smooth((k + 1) / n)
            yield self.pilot.action(self.hold, self.q, self.gap)

    def across(self) -> float:
        """The plug's offset from the grasp point along the closing axis (m)."""
        c = quat_to_mat(self.pilot._wrist()[1]) @ self.pilot.closing_w
        return float((self.plug_pose()[0] - self.pilot.grasp_now()) @ c)

    def regrip(self, s_ref: float):
        """Take the pinch again where it was on the plug when its in-hand position was ``s_ref``: unload, open
        REGRIP_OPEN past the plug (the pads stay close enough to keep it upright), move the pads back along it by
        what it crept and centre them on it as at the start, and close them on it with SQUEEZE_N."""
        yield from self.unload(seconds=0.8)
        yield from self.open_to(self.width + REGRIP_OPEN, 0.15)
        c = quat_to_mat(self.pilot._wrist()[1]) @ self.pilot.closing_w
        end = self.hold + self.up() * (self.in_hand() - s_ref) + c * (self.across() - self.across0)
        yield from self.pilot.move(self.hold, end, self.q, self.gap, 0.25)
        self.hold = end
        yield from self.open_to(self.pilot.squeeze_gap(SQUEEZE_N, self.width), 0.25)

    def raise_grip(self, dist: float):
        """Take the pinch again ``dist`` further up the plug (away from the socket): unload, open RAISE_OPEN past
        the plug, move the pads along it and close them on it with SQUEEZE_N."""
        yield from self.unload(seconds=0.8)
        yield from self.open_to(self.width + RAISE_OPEN, 0.15)
        end = self.hold + self.up() * dist
        yield from self.pilot.move(self.hold, end, self.q, self.gap, 0.25)
        self.hold = end
        yield from self.open_to(self.pilot.squeeze_gap(SQUEEZE_N, self.width), 0.25)

    def insert(self, seated: float, f_max: float, slip: float, ramp: float = PUSH_RAMP, turn: bool = True,
               give: bool = True, seat_n: float = SEAT_HOLD_N):
        """Push the plug home on the pinch (push), regripping whenever it creeps ``slip`` into the hand.  Returns
        whether it seated."""
        s_ref = self.in_hand()
        for _ in range(REGRIPS + 1):
            r = yield from self.push(seated, f_max, slip, ramp=ramp, turn=turn, give=give, seat_n=seat_n)
            if r == "seated":
                return True
            if r != "slipped":
                return False
            yield from self.regrip(s_ref)
        return False

    def let_go(self, seconds: float = 0.6):
        """Open the pads past the plug at the hand's pose, slowly enough that neither pad drags it."""
        yield from self.open_to(self.width + OPEN_EXTRA, seconds)

    def top(self) -> float:
        """The plug's highest point along the socket's axis (world, from its measured box)."""
        box = np1(self.plug.get_AABB()).reshape(2, 3)
        u = self.up()
        return max(float(np.array([box[i, 0], box[j, 1], box[k, 2]]) @ u)
                   for i in (0, 1) for j in (0, 1) for k in (0, 1))

    def height(self) -> float:
        """The plug's extent along the socket's axis (m, from its measured box): its nose to its back."""
        box = np1(self.plug.get_AABB()).reshape(2, 3)
        h = [float(np.array([box[i, 0], box[j, 1], box[k, 2]]) @ self.up()) for i in (0, 1) for j in (0, 1)
             for k in (0, 1)]
        return max(h) - min(h)

    def regrip_above(self, seconds: float = 0.8):
        """Rise until the fingertips clear the plug's top by TIP_CLEAR, then close the fingers into one blade."""
        u = self.up()
        tip = float(self.pilot.grasp_now() @ u) - self.pilot.tip_reach
        up = self.hold + u * (self.top() - tip + TIP_CLEAR)
        yield from self.pilot.move(self.hold, up, self.q, self.gap, seconds)
        self.hold = up
        yield from self.open_to(0.0, 0.4)

    def press_home(self, line_local, closing_local, lever: float, seated: float, f_max: float, seconds: float = 15.0,
                   seat_n: float = SEAT_HOLD_N):
        """Press the plug home on its back with the closed fingertips: over the point of the socket-frame line
        ``line_local`` (along the socket's axis) at the plug's top, the fingers' closing axis along the socket-frame
        direction ``closing_local``; down until they touch, then push() with the plug held square (``lever``: the
        pressed point's distance from the plug's nose).  Returns whether the plug seated."""
        pilot, u = self.pilot, self.up()
        p_s, R_s = self.socket()
        line = p_s + R_s @ np.asarray(line_local, float)
        self.q = pilot.quat_for(-u, R_s @ np.asarray(closing_local, float))
        above = line + u * (self.top() - float(line @ u) + pilot.tip_reach + 2.0 * MM)
        yield from pilot.move(self.hold, above + u * TIP_CLEAR, self.q, 0.0, 0.8)
        yield from pilot.move(above + u * TIP_CLEAR, above, self.q, 0.0, 0.4)
        self.hold = above.copy()
        for _ in range(int(3.0 / self.dt)):
            self.hold = self.hold - u * 2.0 * MM * self.dt
            yield pilot.action(self.hold, self.q, 0.0)
            if self.axial_force() > TOUCH_N:
                break
        r = yield from self.push(seated, f_max, seconds=seconds, press=lever, seat_n=seat_n)
        return r == "seated"

    def retreat(self, wait: float = STAND_S):
        """Lift off ContactBench's 6 cm along the socket's axis (the fingers as they are) and stand still."""
        end = self.hold + self.up() * RETREAT
        yield from self.pilot.move(self.hold, end, self.q, self.gap, 1.4)
        yield from self.pilot.hold(end, self.q, self.gap, wait)

    def open_pressed(self, gap: float, seconds: float, press_n: float):
        """Open the pads to ``gap`` while the hand presses the plug along the socket's axis, with ``press_n`` (N) at
        first and less as the squeeze goes, none once the pads are off the plug: the hand presses through the
        pads, and a press still on when they let go would drop the hand by the arm's give onto the socket."""
        n = max(1, int(seconds / self.dt))
        g0, u = self.gap, self.up()
        for k in range(n):
            self.gap = g0 + (gap - g0) * smooth((k + 1) / n)
            left = float(np.clip((self.width - self.gap) / max(1e-9, self.width - g0), 0.0, 1.0))
            f = self.axial_force() - press_n * left
            self.hold = self.hold + u * float(np.clip(UNLOAD_GAIN * f, -0.5 * MM * self.dt, UNLOAD_SPEED * self.dt))
            yield self.pilot.action(self.hold, self.q, self.gap)

    def release(self, wait: float = STAND_S, unload: bool = True, press_n: float = SEAT_HOLD_N):
        """Unload and open the pads past the plug (``unload``), or open them with the seated plug still pressed
        (open_pressed, from ``press_n``; after a push that stalled at its cap, the hand first eases off to it);
        then lift off and stand still (retreat)."""
        if unload:
            yield from self.unload()
            yield from self.open_to(self.width + OPEN_EXTRA, 1.0)
        else:
            yield from self.unload(seconds=1.0, keep_n=press_n)
            yield from self.open_pressed(self.width + OPEN_EXTRA, 1.0, press_n)
        yield from self.pilot.hold(self.hold, self.q, self.gap, 0.3)
        yield from self.retreat(wait)
