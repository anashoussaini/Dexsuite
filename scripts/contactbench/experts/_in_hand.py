"""In-hand moves shared by the ContactBench in-hand experts (``in_hand_repose``, ``in_hand_grasp_transition``).

The experts turn the held object in the pads' plane, about the closing axis c, by pushing its far end on a fixture
(a fence's face, the groove along it or, for the wrench's jaw, its top) while the hand turns round the pinch and the
pads slip, in a grip set from the pads' measured force (paper Sec. III-A: pushing against the environment,
controlled slip).  Gravity alone turns none of the objects: the pads' torsional friction (the base's PadTorsion,
5 mm times each pad's force) holds even the screw, the lightest, at any grip that holds its weight.  It does draw
the Allen key out along the pads once the grip is lowered under its weight (:func:`draw_out`).  Every move closes
the loop on measured state: the object's pose (as a tracker would report it), the pads' contact forces and the
wrist's contact force.  Nothing here sets scene state.

Angles in the pads' plane (rad, about c): ``theta`` is the object's reference axis from the approach a (the env's
``in_hand()["theta"]``), ``psi`` the same axis from straight down and the hand's ``tilt`` the approach from straight
down, so psi = tilt + theta.  Turning the hand about c by beta adds beta to tilt and, for an object a fixture holds
still, takes beta off theta.

Holding the far end.  A single push (the table, a fence's face) leaves the pads' contact free to pivot about the
object's far end, which carries a long contact sideways across the pads as they slip; with the pads' torsional
friction that took the wrench 16-19 mm across them, on the table or on a face, its handle out of their outline.
:func:`slot_pivot` holds the far end on both sides instead, in the 6 mm groove along a fence's face (the Allen
key's leg, the screwdriver's shaft) or astride a plain fence's 10 mm top (the wrench's 16 mm jaw), and turns the
hand about the pinch, so the pads slip round the pinch's own centre.
"""

from __future__ import annotations

import math

import numpy as np

from dexsuite.environments.single.contactbench.in_hand import FENCE_T
from scripts.contactbench.experts._common import axis_angle, make_env, mat_to_quat, np1, quat_to_mat, smooth

DEG = math.pi / 180.0
# the arm IK's posture cost per joint (make_env's default: 0.02 on every joint), as the tool experts set it: its
# target is the arm's pose at the IK's first solve after reset, so with joint 7 held a yawing or tilting hand swivels
# the elbow instead and lags its target; joint 7 free, the others held
ARM = {"posture_cost": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0]}
UP = np.array([0.0, 0.0, 1.0])
FORCE_GUARD = 15.0          # N on the wrist: stop pushing (the paper's limit is 40 N)
TOUCH_N = 0.15              # N on the wrist: the far end touches the fence


def make_in_hand_env(name: str):
    """The task with the in-hand experts' controllers (``make_env`` with joint 7 free in the arm's IK)."""
    return make_env(name, arm=ARM)


def plane_angle(c, x, ref) -> float:
    """Angle (rad) about c from ``ref`` to ``x`` (both in the plane normal to c)."""
    return math.atan2(float(np.dot(c, np.cross(ref, x))), float(np.dot(ref, x)))


class InHand:
    """The held object's measured pose in the hand, and the hand's moves, for one env (index 0)."""

    def __init__(self, env, pilot, log=None):
        self.env, self.pilot, self.log = env, pilot, log
        g = env.hand_geom
        # the Pilot reads the pads' thickness from their world AABB, which a turned hand inflates
        pilot.pad_t, pilot.q_c = g["pad_t"], g["q_c"]
        pilot.max_gap = 2 * pilot.q_max + pilot.q_c - pilot.pad_t
        self.held = env.held()
        self.kp = float(env.GRIP_KP)
        self.dt = env.control_dt
        self.f_int = 0.0
        self.target = (self.frame()[0], pilot._wrist()[1])

    # ── measurements ──
    def frame(self):
        """The pads' frame (o, a, b, c): their centre, the approach, the in-plane normal, the closing axis."""
        return tuple(np1(t) for t in self.env.pad_frame())

    def pose(self) -> dict[str, float]:
        return {k: float(np1(v)[0]) for k, v in self.env.in_hand().items()}

    def theta(self) -> float:
        return self.pose()["theta"]

    def body(self, pt) -> np.ndarray:
        """A point of the object (body frame) in the world."""
        ent = self.env.obj.entity
        return np1(ent.get_pos()) + quat_to_mat(np1(ent.get_quat())) @ np.asarray(pt, float)

    def axis(self) -> np.ndarray:
        return quat_to_mat(np1(self.env.obj.entity.get_quat())) @ np.asarray(self.held.axis, float)

    def psi(self, c) -> float:
        """The object's axis from straight down, about c."""
        return plane_angle(c, self.axis(), -UP)

    def tilt(self) -> float:
        """The approach from straight down, about the closing axis."""
        o, a, b, c = self.frame()
        return plane_angle(c, a, -UP)

    def pad_force(self) -> float:
        return float(np.mean(self.pilot.pad_forces()))

    def wrist(self) -> float:
        return float(np.linalg.norm(self.pilot.hand_force()))

    # ── the grip ──
    def gap_for(self, newtons: float) -> float:
        """The gap command that squeezes ``newtons`` per pad: the measured gap less the finger drive's travel for
        that force (the drive is a GRIP_KP spring), corrected by a bounded integral of the pads' force error."""
        f = self.pad_force()
        lim = 0.3 * newtons + 0.02
        self.f_int = float(np.clip(self.f_int + 0.1 * (newtons - f), -lim, lim))
        return max(1e-4, self.pilot.gap_now() - 2.0 * max(0.0, newtons + self.f_int) / self.kp)

    # ── moves ──
    def turned(self, P, u, beta, o0, q0):
        """The hand (o0, q0) turned by ``beta`` about the axis ``u`` through the point ``P``."""
        R = axis_angle(u, beta)
        return P + R @ (np.asarray(o0) - P), mat_to_quat(R @ quat_to_mat(q0))

    def turn(self, P, u, beta, seconds, newtons):
        """Turn the hand about u through P by beta over ``seconds`` (smoothstep), squeezing ``newtons``."""
        o0, q0 = self.target
        n = max(1, int(seconds / self.dt))
        for k in range(n):
            o, q = self.turned(P, u, beta * smooth((k + 1) / n), o0, q0)
            yield self.pilot.action(o, q, self.gap_for(newtons))
        self.target = self.turned(P, u, beta, o0, q0)
        yield from self.settle(newtons)

    def settle(self, newtons, seconds=0.25):
        o, q = self.target
        yield from self.pilot.reach(o, q, self.gap_for(newtons), timeout=seconds)

    def hold(self, seconds, newtons):
        o, q = self.target
        for _ in range(max(1, int(seconds / self.dt))):
            yield self.pilot.action(o, q, self.gap_for(newtons))

    def shift(self, d, seconds, newtons):
        o, q = self.target
        n = max(1, int(seconds / self.dt))
        for k in range(n):
            yield self.pilot.action(o + np.asarray(d) * smooth((k + 1) / n), q, self.gap_for(newtons))
        self.target = (o + np.asarray(d), q)

    def fold_bias(self):
        """Make the Pilot's admittance offset part of the target."""
        o, q = self.target
        self.target = (o + self.pilot.bias, q)
        self.pilot.bias = np.zeros(3)

    def say(self, *a):
        if self.log is not None:
            self.log(*a)


def fence_pivot(ih: InHand, alpha0=8 * DEG, below=0.007, f_air=2.5, f_pivot=0.5, n_ref=0.4, n_max=2.0,
                rate=12 * DEG, walk_rate=8 * DEG, tol=1.0 * DEG, seconds=25.0, press_with_hand=False, steer=0.0,
                steer_step=5e-5, steer_cap=0.004):
    """Turn the object in the pads' plane against the vertical face of a fence (``env.fences()``), the hand ending
    upright.  The face pushes on the object's far end at right angles to the object, so it gives the pinch a torque
    without loading it along the object.

    1. Yaw: turn the hand about the vertical through the pinch until the object's far end points straight at the
       face of the fence on its side.
    2. Lean: turn the hand about the closing axis until the object hangs ``alpha0`` off straight down, towards it.
    3. Place: carry the far end to 3 mm (plus the object's measured reach past it, up to 12 mm) outside the face and
       ``below`` under its top, and push the object on the face until the wrist feels TOUCH_N.
    4. Turn: turn the hand back to upright about the pinch, the grip at ``f_pivot``; the turn drives the far end into
       the face, which holds it, so the object keeps its lean while the pinch slips.  The end is driven at
       ``alpha0`` off the face's normal, so the face's friction must hold tan(alpha0) of its push: 0.14 at 8 deg,
       against 0.36 measured (a pressed end dragged on the table, the same 1.0 friction).  The push also slides the
       object a few mm across the slipping pinch, away from the face; an admittance along the face's normal follows
       it, keeping ``n_ref`` on the face, and presses harder (3 % a step, up to ``n_max``) while the object has
       turned more than 2 deg from its lean: by default while it turns back, against the hand (the face turning it
       faster than the hand turns), the rule key1 and the stick were tuned and run with (until 2026-12-09 this
       docstring said "with the hand", which the code never did); with ``press_with_hand`` while it turns with the
       hand, so that the face holds it (the screw, ``in_hand_repose.SCREW``).
    5. Walk: carry the pinch round the far end until the object hangs straight down, the face holding the end; the
       walk waits and the push rises (up to ``n_max``) while the object lags the command by 4 deg.  If the end has
       lost the face and risen to within 4 mm of its top, the hand comes down again (at most 10 mm).

    With ``steer`` (the screw), the turn and the walk also keep the object's axis in the pads' plane.  Every step
    the hand moves along the closing axis by ``steer`` times the far end's offset out of that plane (the grip point
    to the far end, times the sine of the axis' tilt out of the plane), at most ``steer_step`` a step and
    ``steer_cap`` in all.  The face holds the far end, so the pinch's move turns the axis back into the plane.
    """
    th = ih.theta()
    s = 1.0 if th > 0 else -1.0
    o, a, b, c = ih.frame()
    tip_dir = s * np.cross(UP, c)
    fence = max(ih.env.fences(), key=lambda f: -float(np.dot(f["n"], tip_dir)))
    n_f = fence["n"]
    gamma = plane_angle(UP, -n_f, tip_dir)
    yield from ih.turn(ih.body(ih.held.grip), UP, gamma, max(1.0, abs(gamma) / (30 * DEG)), f_air)
    o, a, b, c = ih.frame()
    beta = s * alpha0 - ih.psi(c)
    ih.say("fence yaw", round(gamma / DEG, 1), "lean", round(beta / DEG, 1), "theta", round(ih.theta() / DEG, 1))
    yield from ih.turn(ih.body(ih.held.grip), c, beta, max(1.5, abs(beta) / (25 * DEG)), f_air)
    tip = ih.body(ih.held.tip)
    box = np.asarray(ih.env.obj.entity.get_AABB().reshape(-1, 2, 3)[0].cpu(), float)
    ahead = min(0.012, max(float(np.dot(-n_f, corner - tip)) for corner in box))
    x_lo, x_hi = fence["x"]
    goal = np.array([float(np.clip(tip[0], x_lo + 0.03, x_hi - 0.03)), fence["y"], fence["top"] - below])
    goal = goal + n_f * (0.003 + ahead)
    above = np.array([goal[0], goal[1], max(float(tip[2]), fence["top"] + 0.015)])
    d1 = above - tip
    yield from ih.shift(d1, max(1.0, float(np.linalg.norm(d1)) / 0.06), f_air)
    d2 = goal - ih.body(ih.held.tip)
    yield from ih.shift(d2, max(1.0, float(np.linalg.norm(d2)) / 0.04), f_air)
    o_t, q_t = ih.target
    for _ in range(int(6.0 / ih.dt)):
        o_t = o_t - n_f * 0.005 * ih.dt
        yield ih.pilot.action(o_t, q_t, ih.gap_for(f_air))
        if ih.wrist() > TOUCH_N:
            break
    ih.target = (o_t, q_t)
    yield from ih.hold(0.4, f_pivot)
    ih.say("fence touch", np.round(ih.pilot.hand_force(), 3), "theta", round(ih.theta() / DEG, 2))
    # turn: the hand back to upright about the pinch
    o, a, b, c = ih.frame()
    P = ih.body(ih.held.grip)
    o0, q0 = ih.target
    phi0, psi_t = ih.tilt(), ih.psi(c)
    beta, steps, limit, n = 0.0, 0, int(seconds / ih.dt), n_ref
    lever = float(np.linalg.norm(np.asarray(ih.held.grip, float) - np.asarray(ih.held.tip, float)))
    dc = 0.0                                    # the steer's move along the closing axis

    def steered(dc):
        if steer <= 0:
            return dc
        tilt = math.asin(max(-1.0, min(1.0, float(np.dot(ih.axis(), ih.frame()[3])))))
        d = np.clip(steer * math.sin(tilt) * lever, -steer_step, steer_step)
        return float(np.clip(dc + d, -steer_cap, steer_cap))

    while steps < limit and abs(beta) < abs(phi0):
        th = ih.theta()
        if abs(th) <= tol or s * th < 0 or ih.wrist() > FORCE_GUARD:
            break
        dc = steered(dc)
        beta -= math.copysign(min(rate * ih.dt, abs(phi0) - abs(beta)), phi0)
        lag = s * (ih.psi(c) - psi_t) if press_with_hand else s * (psi_t - ih.psi(c))
        n = min(n_max, n * 1.03) if lag > 2 * DEG else max(n_ref, n * 0.99)
        o1, q1 = ih.turned(P, c, beta, o0, q0)
        yield ih.pilot.action(o1 + c * dc, q1, ih.gap_for(f_pivot))
        ih.pilot.give([n_f], ref=[n], gain=3e-4, limit=0.03)
        steps += 1
        if steps % 20 == 0:
            ih.say("fence turn", round(th / DEG, 2), "beta", round(beta / DEG, 1), "psi", round(ih.psi(c) / DEG, 2),
                   "F", np.round(ih.pilot.hand_force(), 2), "pads", np.round(ih.pilot.pad_forces(), 2), "grip_b",
                   round(ih.pose()["grip_b"] * 1e3, 2))
    o1, q1 = ih.turned(P, c, beta, o0, q0)
    ih.target = (o1 + c * dc, q1)
    ih.fold_bias()
    # walk: the pinch round the far end until the object hangs straight down
    Q, P0 = ih.body(ih.held.tip), ih.body(ih.held.grip)
    o0, q0 = ih.target
    dc0 = dc
    psi0 = ih.psi(c)
    psi_c, P, low = psi0, P0, 0.0
    while steps < limit:
        th, now = ih.theta(), ih.psi(c)
        if abs(th) <= tol or s * th < 0 or s * now <= 0 or ih.wrist() > FORCE_GUARD:
            break
        if abs(psi_c - now) < 4 * DEG:
            psi_c -= s * walk_rate * ih.dt
            n = max(n_ref, n * 0.99)
        else:
            n = min(n_max, n * 1.03)
        if ih.wrist() < TOUCH_N and ih.body(ih.held.tip)[2] > fence["top"] - 0.004:
            low = min(0.010, low + 0.0005)
        P = Q + axis_angle(c, psi_c - psi0) @ (P0 - Q)
        dc = steered(dc)
        yield ih.pilot.action(o0 + P - P0 - UP * low + c * (dc - dc0), q0, ih.gap_for(f_pivot))
        ih.pilot.give([n_f], ref=[n], gain=3e-4, limit=0.03)
        steps += 1
        if steps % 20 == 0:
            ih.say("fence walk", round(th / DEG, 2), "psi", round(now / DEG, 2), "cmd", round(psi_c / DEG, 2), "F",
                   np.round(ih.pilot.hand_force(), 2), "pads", np.round(ih.pilot.pad_forces(), 2))
    ih.target = (o0 + P - P0 - UP * low + c * (dc - dc0), q0)
    ih.fold_bias()
    ih.say("fence done", round(ih.theta() / DEG, 2), "steps", steps, "wrist", round(ih.wrist(), 2), "steer",
           round(dc * 1e3, 2))
    yield from ih.hold(0.3, 3.0)
    yield from ih.shift(n_f * 0.012, 0.8, 3.0)


def slot_pivot(ih: InHand, below=0.010, f_air=2.5, f_pivot=0.4, f_hold=3.0, jam_n=0.3, jam_max=20 * DEG,
               rate=12 * DEG, over=20 * DEG, tol=1.0 * DEG, seconds=25.0, follow=0.0, cap=0.02, stop_rate=0.0,
               stop_after=0.0):
    """Turn the object in the pads' plane with its far end held on both sides by a fence, the hand ending along the
    object: in the groove along the fence's face (``env.fences()[k]["groove"]``) or, where the fences have none,
    astride the fence's top (the wrench's jaw over it).

    1. Yaw, as in :func:`fence_pivot`: the far end points at the fence on its side.
    2. Lean: turn the hand about the closing axis until the object hangs straight down.
    3. Place: carry the far end over the groove's mid-plane, or the fence's (measured again and corrected once),
       and lower it ``below`` the fence's top.
    4. Load: turn the hand and the object together (the grip at ``f_air``) about the far end, the way the turn will
       go, until the end bears on both walls (the wrist feels ``jam_n``; at most ``jam_max``).
    5. Turn: turn the hand about the pinch, the grip at ``f_pivot``, until theta is within ``tol`` (at most ``over``
       past upright).  The walls hold the object, so the pads slip round the pinch's own centre.  (A single push,
       as on a plain face, leaves the pads' contact free to pivot about its far end, which carries a long contact
       sideways out of the pads.)  With ``follow`` the hand also follows the pinch's slip in the pads: each step it
       moves by ``follow`` times the grip point's offset in the pads from where the turn began, ``cap`` in all.  With
       ``stop_rate`` it stops following once the object, having turned ``stop_after`` with the hand, turns less than
       ``stop_rate`` times the hand's turn in 0.5 s: its far end has jammed, and from then on the pads, no longer
       moving with the pinch, also brake it.  (The wrench's jaw, 16 mm across on the 10 mm fence, turns up to 31
       deg further with the hand before it jams, 37-41 deg from vertical, carrying the grip point up to 36 mm; past
       the jam the follow's own pull can turn it on, its jaw climbing the fence.)
    6. Unload: squeeze ``f_hold`` and turn the hand and the object together about the far end until the object
       hangs straight down, free of the walls.
    """
    th = ih.theta()
    s = 1.0 if th > 0 else -1.0
    o, a, b, c = ih.frame()
    tip_dir = s * np.cross(UP, c)
    fence = max(ih.env.fences(), key=lambda f: -float(np.dot(f["n"], tip_dir)))
    seat = fence["groove"] if fence["groove"] is not None else float(fence["y"] - 0.5 * FENCE_T * fence["n"][1])
    gamma = plane_angle(UP, -fence["n"], tip_dir)
    yield from ih.turn(ih.body(ih.held.grip), UP, gamma, max(1.0, abs(gamma) / (30 * DEG)), f_air)
    o, a, b, c = ih.frame()
    beta = -ih.psi(c)
    ih.say("slot yaw", round(gamma / DEG, 1), "lean", round(beta / DEG, 1), "theta", round(ih.theta() / DEG, 1))
    yield from ih.turn(ih.body(ih.held.grip), c, beta, max(1.5, abs(beta) / (25 * DEG)), f_air)
    x_lo, x_hi = fence["x"]
    tip = ih.body(ih.held.tip)
    goal = np.array([float(np.clip(tip[0], x_lo + 0.03, x_hi - 0.03)), seat, fence["top"] - below])
    above = np.array([goal[0], goal[1], max(float(tip[2]), fence["top"] + 0.015)])
    for _ in range(2):
        d = above - ih.body(ih.held.tip)
        yield from ih.shift(d, max(0.6, float(np.linalg.norm(d)) / 0.06), f_air)
        yield from ih.settle(f_air, seconds=0.5)
    d = goal - ih.body(ih.held.tip)
    yield from ih.shift(d, max(1.0, float(np.linalg.norm(d)) / 0.02), f_air)
    yield from ih.settle(f_pivot, seconds=0.4)
    ih.say("slot in", np.round((ih.body(ih.held.tip) - goal) * 1e3, 2), "wrist", round(ih.wrist(), 2))
    o, a, b, c = ih.frame()
    phi0 = ih.tilt()
    Q, (o0, q0), beta = ih.body(ih.held.tip), ih.target, 0.0
    while abs(beta) < jam_max and ih.wrist() < jam_n:
        beta -= math.copysign(0.5 * rate * ih.dt, phi0)
        yield ih.pilot.action(*ih.turned(Q, c, beta, o0, q0), ih.gap_for(f_air))
    ih.target = ih.turned(Q, c, beta, o0, q0)
    yield from ih.hold(0.3, f_pivot)
    ih.say("slot loaded", round(beta / DEG, 1), "psi", round(ih.psi(c) / DEG, 2), "wrist", round(ih.wrist(), 2))
    P = ih.body(ih.held.grip)
    o0, q0 = ih.target
    phi0 = ih.tilt()
    p0 = ih.pose()
    off, beta, psis, held, n_rate = np.zeros(3), 0.0, [], False, int(round(0.5 / ih.dt))
    for step in range(int(seconds / ih.dt)):
        th = ih.theta()
        if abs(th) <= tol or s * th < 0 or abs(beta) >= abs(phi0) + over or ih.wrist() > FORCE_GUARD:
            break
        beta -= math.copysign(rate * ih.dt, phi0)
        if follow:
            p, (_, a_n, b_n, _) = ih.pose(), ih.frame()
            if stop_rate > 0 and not held:
                psis.append(ih.psi(c))
                held = (len(psis) > n_rate and abs(psis[-1] - psis[0]) >= stop_after
                        and abs(psis[-1] - psis[-1 - n_rate]) < stop_rate * n_rate * rate * ih.dt)
                if held:
                    ih.say("slot jammed", round(psis[-1] / DEG, 2), "off", np.round(off * 1e3, 1))
            if not held:
                off = off + follow * ((p["grip_a"] - p0["grip_a"]) * a_n + (p["grip_b"] - p0["grip_b"]) * b_n)
            off = off * min(1.0, cap / max(1e-9, float(np.linalg.norm(off))))
        o_t, q_t = ih.turned(P, c, beta, o0, q0)
        yield ih.pilot.action(o_t + off, q_t, ih.gap_for(f_pivot))
        if (step + 1) % 20 == 0:
            ih.say("slot turn", round(th / DEG, 2), "beta", round(beta / DEG, 1), "psi", round(ih.psi(c) / DEG, 2),
                   "F", np.round(ih.pilot.hand_force(), 2), "pads", np.round(ih.pilot.pad_forces(), 2), "grip_b",
                   round(ih.pose()["grip_b"] * 1e3, 2), "off", np.round(off * 1e3, 1))
    o_t, q_t = ih.turned(P, c, beta, o0, q0)
    ih.target = (o_t + off, q_t)
    ih.say("slot done", round(ih.theta() / DEG, 2), "wrist", round(ih.wrist(), 2))
    yield from ih.hold(0.3, f_hold)
    psi = ih.psi(c)
    yield from ih.turn(ih.body(ih.held.tip), c, -psi, max(1.0, abs(psi) / (10 * DEG)), f_hold)


def upright(ih: InHand, newtons: float):
    """Turn the hand, and the object with it, about the pinch until the approach points straight down."""
    o, a, b, c = ih.frame()
    beta = -ih.tilt()
    if abs(beta) > 0.5 * DEG:
        yield from ih.turn(ih.body(ih.held.grip), c, beta, max(1.0, abs(beta) / (25 * DEG)), newtons)


def lift(ih: InHand, newtons: float, up=0.03):
    """Squeeze ``newtons``, then raise the hand by ``up``."""
    yield from ih.hold(0.3, newtons)
    ih.fold_bias()
    yield from ih.shift(UP * up, 1.0, newtons)


def draw_out(ih: InHand, margin=0.001, f_hold=3.0, f_slide=0.003, ramp=1.5, seconds=6.0, touch=0.002):
    """Controlled slip, the hand upright: lower the grip from the pads' measured force towards ``f_slide`` per pad
    over ``ramp`` (raising it again while a pad reads under ``touch``) so that the object slides out of the pads
    under its own weight, until its root is ``margin`` past ``Held.clear``; then squeeze ``f_hold``.  Nothing to do
    if it already is.  (The slot pivot leaves the Allen key's root 14.7 mm out, 0.3 mm short, on one seed of three;
    the key, 1.93 g, then slides at about 16 mN per pad.)"""
    need = ih.held.clear + margin
    p = ih.pose()
    if p["root_out"] >= need:
        return
    ih.say("draw out", "root_out", round(p["root_out"] * 1e3, 2), "need", round(need * 1e3, 2))
    f = max(f_slide, ih.pad_force())
    k = (f_slide / f) ** (ih.dt / ramp)
    for _ in range(int(seconds / ih.dt)):
        if ih.pose()["root_out"] >= need:
            break
        f = f * 1.25 if min(ih.pilot.pad_forces()) < touch else max(f_slide, f * k)
        ih.f_int = 0.0              # the integral is for a held squeeze; here it would wind up and open the pads
        yield ih.pilot.action(*ih.target, ih.gap_for(f))
    ih.f_int = 0.0
    yield from ih.hold(0.5, f_hold)
    ih.say("drawn", "root_out", round(ih.pose()["root_out"] * 1e3, 2))
