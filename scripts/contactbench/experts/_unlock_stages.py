"""The stages of the ``cb_unlock_and_open_door`` expert (``unlock_and_open_door``), their guards and the force probe
they read.

A stage is a generator ``stage(env, pilot, extra, prm)``: it yields ``Pilot`` actions and returns its result, a dict
with ``"fail"`` in it when the stage failed.  ``extra`` carries what a stage leaves for the stages after it (where key
1 was pinched, the pads' gap in that pinch, ...); ``prm`` holds the settings, each read with its default.  The expert
runs them in this order, each in its guards:

  front half (key 1 out of the keychain and held): ``ring64``, ``lay64``, ``k1_hold``, each in ``guard61`` (the
  stage's commands paced by ``pacer``, ``guard``'s lost-path check, the hand-force checks);
  back half (key 1 into the lock, the lock turned, the door opened): ``lay26``, ``relay30``, ``dbow26``, ``pitch26``,
  ``lean23``, ``push25``, ``unwind18``, ``knob``, each in ``guard`` (the lost-path check), ``ikguard`` (every action
  checked on the arm controller's own IK first) and ``guard15`` (the hand-force checks and key 1's grip).

The numbers in the names (``ring64``, ``lay26``, ``guard15``) tell apart the versions of a stage that the expert's
development went through; docs/contactbench_tasks/doors.md (C03) uses the same names.

``install_probe`` puts a ``ForceProbe`` among the env's physics-step hooks: the net contact force on each arm link
(as 10 ms means) and, within each control step, the largest 10 ms mean of the wrist force and of the arm links.  The
guards read it (``wrist_in_step``, ``arm_in_step``, ``arm_now``); the expert calls ``ForceProbe.restart`` before each
action it sends.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial import ConvexHull, Delaunay, cKDTree

from dexsuite.environments.single.contactbench._base import TABLE_Z
from dexsuite.environments.single.contactbench.doors import _quat_mat
from dexsuite.environments.single.contactbench.pick_place import KEY_ASSETS, KEY_HOLE, linking_number
from scripts.contactbench.experts import grasp_target_key_from_keychain as G, turn_doorknob as K
from scripts.contactbench.experts._common import axis_angle, mat_to_quat, np1, quat_mul, quat_to_mat, smooth, unit
from scripts.contactbench.experts._doors import leaf_top as leaf_top_d, turn_toward, wrist_joint
from scripts.contactbench.experts.grasp_target_key_from_keychain import OPEN_CLEAR, _finger_forces, close_on_key


# ── the force probe ──────────────────────────────────────────────────────────────────────────────────────────────


class ForceProbe:
    """Every physics step (one of env._hooks): the net contact force on each arm link (the arm entity's links that are
    not the gripper's), as its mean over the last five physics steps (10 ms); and within each control step (restart()
    begins one) the largest 10 ms mean of the wrist force (the env's own window, the one its 40 N rule reads) and of
    the arm links."""

    def __init__(self, env):
        self.env = env
        arm = env.robot.arm_ent
        names = [link.name for link in arm.links]
        keep = list(range(len(names)))
        hand = getattr(env.robot, "hand_ent", None)
        if hand is not None and hand is arm:
            hand_names = set(getattr(env.robot.gripper, "link_names", ()) or ())
            keep = [i for i, n in enumerate(names) if n not in hand_names]
        self.arm, self.keep, self.links = arm, keep, [names[i] for i in keep]
        self.buf = []
        self.now = (0.0, None)
        self.restart()

    def restart(self):
        """A control step begins: the in-step maxima start again."""
        self.w_mean, self.w_arm, self.n_pre = 0.0, 0.0, 0

    def wrist_window(self):
        """The wrist force's 10 ms mean now (N)."""
        return float(self.env._wrist_buf.mean(dim=1).norm(dim=-1)[0])

    def pre_step(self):
        self.n_pre += 1
        if self.n_pre > 1:         # the window after the step before this one (the step's last: wrist_in_step)
            self.w_mean = max(self.w_mean, self.wrist_window())

    def post_step(self):
        f = self.arm.get_links_net_contact_force().reshape(self.env._B, -1, 3)[0]
        self.buf.append(f[self.keep].clone())
        if len(self.buf) > 5:
            self.buf.pop(0)
        m = torch.stack(self.buf).mean(dim=0).norm(dim=-1)
        j = int(torch.argmax(m))
        self.now = (float(m[j]), self.links[j])
        self.w_arm = max(self.w_arm, self.now[0])


def install_probe(env):
    """env's force probe, put among its physics-step hooks the first time."""
    pr = getattr(env, "_c03_probe", None)
    if pr is None:
        pr = ForceProbe(env)
        env._hooks.append(pr)
        env._c03_probe = pr
    return pr


def wrist_in_step(env):
    """The wrist force's largest 10 ms mean (N) over the physics steps of the control step just done."""
    pr = env._c03_probe
    return max(pr.w_mean, pr.wrist_window())


def arm_in_step(env):
    """The arm links' largest 10 ms mean (N) over the physics steps of the control step just done."""
    return env._c03_probe.w_arm


def arm_now(env):
    """(N, link): the largest of the arm links' 10 ms means at the last physics step, and that link."""
    return env._c03_probe.now


# ── the ring's rim pinch and lift ────────────────────────────────────────────────────────────────────────────────


HOVER = 0.06


RIM_ABOVE = 0.025            # m, the grasp point over the ring's centre (the pads bear on the rim 8 mm from their tips)


RIM_GAP = 0.040              # m, the open pads' gap round the ring's 26 mm, outside the row of keys


RIM_SQUEEZE = 25.0           # N per finger on the rim (it pivots about the pinch axis under less)


LIFT_Z = 0.0660


LIFT_PATH = ((0.024, 0.0665), (0.029, 0.0700), (0.040, 0.0705), (0.060, 0.0850))


LIFT_RATE = 0.015            # m/s


# ── the keychain's parts; the doorknob ───────────────────────────────────────────────────────────────────────────


UP = np.array([0.0, 0.0, 1.0])


def verts(part):
    return np.concatenate([np1(g.get_verts()).reshape(-1, 3) for g in part.entity.geoms])


def parts(env):
    d = dict(env.keychain)
    d["ring"] = env.ring
    return d


def key1_pose(env):
    k = env.keychain["key1"].entity
    return np1(k.get_pos()), quat_to_mat(np1(k.get_quat()))


def _yaw_between(Ra, Rb):
    """The rotation about UP (rad, ccw) that best takes frame Ra onto Rb, and the residual rotation (axis, angle)."""
    M = Rb @ Ra.T
    psi = math.atan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1])
    Rr = Rb @ (axis_angle(UP, psi) @ Ra).T
    ang = math.acos(max(-1.0, min(1.0, (float(np.trace(Rr)) - 1.0) / 2.0)))
    if ang < 1e-9:
        return psi, (UP, 0.0)
    ax = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]) / (2.0 * math.sin(ang))
    return psi, (ax, ang)


def knob(env, pilot, extra, prm):
    pilot.bias = np.zeros(3)
    pilot.trim = np.zeros(3)
    yield from K.policy(env, pilot)
    return {"door_deg": round(math.degrees(float(np1(env.door_angle())[0])), 2)}


def row_rank(env, c_ax):
    """The keychain's parts ordered along c_ax (their positions from the ring's centre), and key 1's place."""
    rc = np1(env.ring_pose()[0])
    pos = {t: float((np1(p.entity.get_pos()) - rc) @ c_ax) for t, p in env.keychain.items()}
    order = sorted(pos, key=pos.get)
    return order, order.index("key1")


# ── the front rail, smoothstep moves, key 1's blade pinches ──────────────────────────────────────────────────────


def rail(env):
    """The door frame's front rail: a point on its face (mid-length, table height), its outward normal n (towards
    the robot) and its direction t."""
    qd = np1(env.door.entity.get_quat())
    yaw = 2 * math.atan2(qd[3], qd[0])
    lx = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    n = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    best = None
    for g in env.door.entity.get_link("frame").geoms:
        V = np1(g.get_verts()).reshape(-1, 3)
        if V[:, 2].max() > 0.013:
            continue
        ext = float(np.ptp(V @ lx))
        if best is None or ext > best[0]:
            best = (ext, V)
    V = best[1]
    face = float((V @ n).max())
    mid = 0.5 * (float((V @ lx).max()) + float((V @ lx).min()))
    p = lx * mid + n * face
    p[2] = TABLE_Z
    return p, n, lx


def fast_to(pilot, p0, p1, q0, q1, gap, seconds, dt):
    n = max(1, int(seconds / dt))
    for k in range(n):
        s = smooth((k + 1) / n)
        yield pilot.action(p0 + (p1 - p0) * s, turn_safe(q0, q1, s), gap)


BLADE = (0.012, 0.014, 0.016, 0.018, 0.020, 0.022, 0.024, 0.026)


def plan_blade(env, stations=BLADE, dz=0.0005):
    """Key 1's blade pinches: (blocked, -grip), (fingertips' centre, closing axis, half width, blocked), station;
    the fingertips dz over key 1's lowest point under the pads."""
    part = env.keychain["key1"]
    p = np1(part.entity.get_pos())
    R = quat_to_mat(np1(part.entity.get_quat()))
    own = np.concatenate(G._hulls(part))
    others = [h for q in parts(env).values() if q is not part for h in G._hulls(q)]
    v = R[:, 0] - UP * R[2, 0]
    v = v / np.linalg.norm(v) if np.linalg.norm(v) > 0.3 else np.cross(R[:, 1], UP)
    v /= np.linalg.norm(v)
    u = np.cross(UP, v)
    out = []
    for xp in stations:
        c = p + R @ np.array([xp, 0.0, 0.0])
        lu, lv = (own - c) @ u, (own - c) @ v
        under = np.abs(lv) <= G.PAD_HALF_W
        if not under.any():
            continue
        hi, lo = lu[under].max(), lu[under].min()
        on_hi, on_lo = lu[under] >= hi - G.EDGE_TOL, lu[under] <= lo + G.EDGE_TOL
        grip = min(np.ptp(lv[under][on_hi]), np.ptp(lv[under][on_lo]))
        c = c + u * 0.5 * (hi + lo)
        half = 0.5 * (hi - lo)
        z_low = max(TABLE_Z, float(own[under][:, 2].min()) - 0.0004)
        tip_w = z_low + G.TIP_OVER + dz - c[2]
        nb = pin_blocked_dense(others, c, u, v, half, tip_w)
        out.append(((nb, -grip), (c + UP * tip_w, u, half, nb), xp))
    return out


# ── the fingers' squeeze, key 1 in the hand, checked moves ───────────────────────────────────────────────────────


KP = 4000.0


TURN_NEED = 110 * math.pi / 180


def ff(pilot):
    return [round(f, 2) for f in _finger_forces(pilot)]


def servo_gap(pilot, newtons):
    """The gap command that squeezes whatever the pads hold now with newtons per finger (a constant-force command:
    the drive is a spring to its target, so a key that rolls or shifts in the pads stays squeezed)."""
    return max(1e-4, pilot.gap_now() - 2.0 * newtons / float(getattr(pilot.env, "GRIP_KP", KP)))


def kih(env, pilot):
    """Key 1's MEASURED pose in the wrist frame: (its origin from the grasp point, rotation)."""
    kp, R = key1_pose(env)
    Rw = quat_to_mat(pilot._wrist()[1])
    return Rw.T @ (kp - pilot.grasp_now()), Rw.T @ R


def go(pilot, p0, p1, q0, q1, seconds, gap=None, F=None):
    """Grasp point p0 -> p1 (smoothstep) and wrist q0 -> q1 (slerp) over seconds; the fingers at gap, or squeezing
    with F N per finger."""
    n = max(1, int(seconds / pilot.env.control_dt))
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    for k in range(n):
        s = smooth((k + 1) / n)
        yield pilot.action(p0 + (p1 - p0) * s, turn_safe(q0, q1, s), servo_gap(pilot, F) if F else gap)


# ── the arm's kinematics ─────────────────────────────────────────────────────────────────────────────────────────


SEED_DOWN = {1.0: (-0.25, 0.35, -0.09, -2.10, 0.05, 2.45, -2.73), -1.0: (-0.31, 0.35, -0.02, -2.10, 0.01, 2.45, 0.44)}


def q_arm(env):
    return np.asarray(env.robot.arm_ent.get_dofs_position().cpu()).reshape(-1)[:7].astype(float)


def fk_grasp(env, pilot, q):
    arm, link = env.robot.arm_ent, env.robot.arm_ctrl._link
    pos, quat = arm.forward_kinematics(torch.tensor(q, dtype=torch.float32))
    i = link.idx_local
    p = np.asarray(pos.cpu()).reshape(-1, 3)[i].astype(float)
    qq = np.asarray(quat.cpu()).reshape(-1, 4)[i].astype(float)
    return p + quat_to_mat(qq) @ pilot.grasp_w, qq


def ik(env, pilot, gp, q, seed_q):
    arm, link = env.robot.arm_ent, env.robot.arm_ctrl._link
    wp = pilot.wrist_for(gp, q)
    sol, err = arm.inverse_kinematics(link=link, pos=wp, quat=q, init_qpos=torch.tensor(seed_q, dtype=torch.float32),
                                      max_samples=1, max_solver_iters=200, return_error=True)
    e = np.asarray(err.cpu()).reshape(-1)
    return (np.asarray(sol.cpu()).reshape(-1)[:7].astype(float), float(np.linalg.norm(e[:3])),
            float(np.linalg.norm(e[3:])))


# ── joint paths ──────────────────────────────────────────────────────────────────────────────────────────────────


V_J, A_J = 0.9, 3.0           # rad/s, rad/s^2: the joint paths' speed (under the controller's 1 rad/s) and ramp


V_JTRAP = None


V_CART, W_CART = None, None


Q_LO = np.array([-2.897, -1.763, -2.897, -3.072, -2.897, -0.018, -2.897])


Q_HI = np.array([2.897, 1.763, 2.897, -0.070, 2.897, 3.752, 2.897])


def trap(D, V=V_J, A=A_J):
    """Duration and the path parameter s(t) of a trapezoid (triangle if short) speed profile over distance D."""
    if D < 1e-6:
        return 0.05, lambda t: 1.0
    ta = V / A
    if D < V * ta:
        ta = math.sqrt(D / A)
        V = A * ta
    T = D / V + ta

    def s(t):
        t = min(max(t, 0.0), T)
        if t < ta:
            d = 0.5 * A * t * t
        elif t > T - ta:
            d = D - 0.5 * A * (T - t) ** 2
        else:
            d = 0.5 * A * ta * ta + V * (t - ta)
        return d / D
    return T, s


def ik_near(env, pilot, gp, q, seeds, margin=0.08):
    """IK solutions for (gp, q) from the current joints and the seeds with every joint margin inside its limits,
    nearest (max joint distance) first."""
    q_now = q_arm(env)
    sols = []
    for sd in [q_now] + [np.asarray(s, float) for s in seeds]:
        sol, e_p, e_r = ik(env, pilot, gp, q, sd)
        if e_p > 1e-3 or e_r > 1e-2 or float(np.minimum(sol - Q_LO, Q_HI - sol).min()) < margin:
            continue
        if any(np.abs(sol - s).max() < 0.05 for _, s in sols):
            continue
        sols.append((float(np.abs(sol - q_now).max()), sol))
    sols.sort(key=lambda t: t[0])
    return [s for _, s in sols]


def jtrap(env, pilot, q1, gap=None, F=None, rec=None):
    """The arm from its joints now to q1 along a straight joint path (trapezoid speed), commanded as FK poses; with
    V_CART or W_CART set, slower where the hand's peak speed or turn rate along the path would pass them."""
    q0 = q_arm(env)
    V, D = V_J if V_JTRAP is None else V_JTRAP, float(np.abs(q1 - q0).max())
    if (V_CART or W_CART) and D > 1e-6:
        m = 40
        pts = [fk_grasp(env, pilot, q0 + (q1 - q0) * i / m) for i in range(m + 1)]
        dg = m * max(float(np.linalg.norm(pts[i + 1][0] - pts[i][0])) for i in range(m))
        dr = m * max(2.0 * math.acos(min(1.0, abs(float(np.asarray(pts[i + 1][1]) @ np.asarray(pts[i][1])))))
                     for i in range(m))
        if V_CART and dg > 1e-9:
            V = min(V, V_CART * D / dg)
        if W_CART and dr > 1e-9:
            V = min(V, math.radians(W_CART) * D / dr)
    T, s_of = trap(D, V=V)
    pilot.trim = np.zeros(3)
    n = max(1, int(math.ceil(T / env.control_dt)))
    emax = 0.0
    for k in range(n):
        g, qq = fk_grasp(env, pilot, q0 + (q1 - q0) * s_of((k + 1) * env.control_dt))
        yield pilot.action(g, qq, servo_gap(pilot, F) if F else gap)
        emax = max(emax, float(np.linalg.norm(pilot.grasp_now() - g)))
    if rec is not None:
        rec.update({"T": round(T, 2), "path_emax_mm": round(emax * 1e3, 1)})
        if V_CART or W_CART:
            rec["jtrap_v"] = round(V, 3)


def wall(env):
    """The front rail's face: a point on it (table height) by the lock along it, its outward normal n (towards the
    robot), its direction t (towards the knob), and how far behind its face the leaf's front face is (m)."""
    f0, n, t = rail(env)
    axis_p = np1(env.plug_axis()[0])
    knob_p = np1(env.door.entity.get_link("knob").get_pos())
    if float((knob_p - axis_p) @ t) < 0:
        t = -t
    p = f0 + t * float((axis_p - f0) @ t)
    p[2] = TABLE_Z
    back = np.inf
    for g in env.door.entity.get_link("leaf").geoms:
        V = np1(g.get_verts()).reshape(-1, 3)
        if V[:, 2].max() - TABLE_Z > 0.02:
            back = min(back, -float(((V - p) @ n).max()))
    return p, n, t, back


def ref_wrist(env, pilot, extra):
    q7, lo, hi = wrist_joint(env)
    extra.update({"q7_ref": q7, "q_ref": np.asarray(pilot.last_q), "q7_lo": lo, "q7_hi": hi})


def pace_joint_paths(v_joint, v_cart, w_cart):
    """The limits of the joint-space paths to come: the joints' speed (rad/s), the hand's speed (m/s) and turn rate
    (deg/s); None for the paths' own timing."""
    global V_JTRAP, V_CART, W_CART
    V_JTRAP, V_CART, W_CART = v_joint, v_cart, w_cart


# ── surface points, the fingers' volume, guarded moves; the keychain laid ────────────────────────────────────────


def surface_points(H, step=0.0012):
    """A convex hull's vertices and its faces sampled on a barycentric grid about step apart (world, (n, 3))."""
    try:
        hull = ConvexHull(H)
    except Exception:
        return H
    out = [H]
    for s in hull.simplices:
        A, B, C = H[s]
        L = max(np.linalg.norm(B - A), np.linalg.norm(C - A), np.linalg.norm(C - B))
        k = int(math.ceil(L / step))
        if k < 2:
            continue
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        m = (i + j) <= k
        a, b = i[m] / k, j[m] / k
        out.append(A + a[:, None] * (B - A) + b[:, None] * (C - A))
    return np.concatenate(out)


def dense(env, skip=("key1",)):
    """Every other part's (and the ring's) hulls, sampled densely: {name: (n, 3)}."""
    return {name: np.concatenate([surface_points(H) for H in G._hulls(p)])
            for name, p in parts(env).items() if name not in skip}


def scene_points(env, center, radius=0.08):
    """The door's and the board's collision surfaces within radius (box) of center, densely sampled (world)."""
    out = []
    for ent in (env.door.entity, env.board.entity):
        for g in ent.geoms:
            try:
                H = np1(g.get_verts()).reshape(-1, 3)
            except Exception:
                continue
            lo, hi = H.min(0), H.max(0)
            if np.any(lo > center + radius) or np.any(hi < center - radius):
                continue
            P = surface_points(H)
            P = P[np.all(np.abs(P - center) <= radius, axis=1)]
            if len(P):
                out.append(P)
    return np.concatenate(out) if out else np.zeros((0, 3))


FINGER_HALF_W = 0.0137


FINGER_W_SLOPE = 0.07


FINGER_H = 0.045


def finger_hits(P, c, u, v, half, margin=0.0006, h_lo=-0.0002, h_hi=FINGER_H):
    """How many points of P lie in either finger's volume (the fingertips' centre at c, open to half + OPEN_CLEAR)."""
    d = P - c
    lu, lv, h = d @ u, d @ v, d @ UP
    m = (h >= h_lo) & (h <= h_hi) & (np.abs(lv) <= FINGER_HALF_W + FINGER_W_SLOPE * np.maximum(h, 0.0) + margin)
    lu, h = lu[m], h[m]
    inner = half - margin
    outer = half + G.OPEN_CLEAR + G.FINGER_TIP_T + G.FINGER_SLOPE * np.maximum(h, 0.0) + margin
    return int(((np.abs(lu) >= inner) & (np.abs(lu) <= outer)).sum())


def hf(pilot):
    return float(np.linalg.norm(pilot.hand_force()))


def guarded(pilot, p0, p1, q, gap, speed, f_max):
    """The grasp point p0 -> p1 at speed (m/s), the fingers at gap; stops where the hand or a finger bears more than
    f_max.  Returns (reached, where it stopped)."""
    dt = pilot.env.control_dt
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / speed / dt)))
    for k in range(n):
        p = p0 + (p1 - p0) * (k + 1) / n
        yield pilot.action(p, q, gap)
        if hf(pilot) > f_max or max(_finger_forces(pilot)) > f_max:
            return False, p
    return True, p1


def horiz(v):
    v = np.asarray(v, float)
    return v - UP * float(v @ UP)


def pin_blocked_dense(others, c, u, v, half, tip_w, margin=0.0005, ztol=0.0002):
    """Whether a pinch is blocked, on densely sampled surfaces: how many points of the other parts' surfaces (others:
    their hull vertex arrays, sampled by surface_points) lie in either finger's volume (finger_hits), the fingertips'
    centre c raised tip_w (the frame's width)."""
    P = np.concatenate([surface_points(H) for H in others])
    return finger_hits(P, c + UP * tip_w, u, v, half, margin=margin, h_lo=-ztol)


def lay14(env, pilot, extra, prm):
    """Lay the keychain (held by the rim pinch) over a patch in front of the rail, variants by mode: "drop" (lower
    until the lowest part is drop_h above the table, let the swing die out, let go), "drag" (lower until it is 2 mm
    above, then on down drag_dz while moving drag_len along the row (+-c) or across it (+-w), let go).  Then rise
    and let the pile settle.  Reports the wrist force over the lay."""
    dt = env.control_dt
    q, g = np.asarray(extra["q_rim"]), float(extra["g_rim"])
    p_now = np.asarray(pilot.last_p, float)
    f0, n, t = rail(env)
    c_ax = unit(horiz(quat_to_mat(q) @ pilot.closing_w))
    w_ax = np.cross(UP, c_ax)
    order, i1 = row_rank(env, c_ax)
    low = min(float(verts(p)[:, 2].min()) for p in parts(env).values())
    target = f0 + n * prm.get("d_spot", 0.10) + t * prm.get("off_t", -0.04)
    over = np.array([target[0], target[1], p_now[2]])
    peak = [0.0]

    def track(gen):
        for a in gen:
            yield a
            peak[0] = max(peak[0], hf(pilot))
    yield from track(fast_to(pilot, p_now, over, q, q, g, prm.get("t_carry", 1.8), dt))
    mode = prm.get("mode", "drop")
    h = prm.get("drop_h", 0.010) if mode == "drop" else 0.002
    down = over.copy()
    down[2] = over[2] - (low - TABLE_Z - h)
    yield from track(fast_to(pilot, over, down, q, q, g, prm.get("t_down", 1.5), dt))
    for k in range(int(prm.get("t_damp", 1.5) / dt)):
        yield pilot.action(down, q, g)
        v = max(float(np.linalg.norm(np1(p.entity.get_dofs_velocity())[:3])) for p in parts(env).values())
        if k * dt > 0.3 and v < 0.01:
            break
    p = down.copy()
    if mode == "drag":
        d = {"+c": c_ax, "-c": -c_ax, "+w": w_ax, "-w": -w_ax}[prm.get("drag_dir", "+w")]
        L, dz = prm.get("drag_len", 0.04), prm.get("drag_dz", 0.02)
        n_d = int(prm.get("t_drag", 2.5) / dt)
        for k in range(n_d):
            f = smooth((k + 1) / n_d)
            yield pilot.action(down + d * L * f - UP * dz * f, q, g)
            peak[0] = max(peak[0], hf(pilot))
            if hf(pilot) > prm.get("f_stop", 3.0):
                break
        p = np.asarray(pilot.last_p)
    m = int(0.3 / dt)
    for k in range(m):
        yield pilot.action(p, q, g + (0.040 - g) * smooth((k + 1) / m))
    up_p = p + UP * 0.05
    yield from track(fast_to(pilot, p, up_p, q, q, 0.040, 0.6, dt))
    for _k in range(int(prm.get("t_settle", 1.5) / dt)):
        yield pilot.action(up_p, q, 0.040)
    kp, R = key1_pose(env)
    return {"order": order, "i1": i1, "mode": mode, "z_up": round(float(R[2, 2]), 3), "hf_max": round(peak[0], 2),
            "tops_mm": {tok: round((float(verts(pp)[:, 2].max()) - TABLE_Z) * 1e3, 1)
                        for tok, pp in parts(env).items()}}


# ── key 1's tip-end pinch ────────────────────────────────────────────────────────────────────────────────────────


def plan_pick14(env, D, stations, yaws, dz=0.0005):
    """Key 1's pinches: (hits, -edge contact), (fingertips' centre, u, v, half), station, yaw (deg)."""
    part = env.keychain["key1"]
    p = np1(part.entity.get_pos())
    R = quat_to_mat(np1(part.entity.get_quat()))
    hulls = G._hulls(part)
    own = np.concatenate(hulls)
    own_d = np.concatenate([surface_points(H, 0.0008) for H in hulls])
    P = np.concatenate(list(D.values()) + [scene_points(env, p, 0.1)])
    v0 = R[:, 0] - UP * R[2, 0]
    if np.linalg.norm(v0) < 0.3:
        return []
    v0 = v0 / np.linalg.norm(v0)
    out = []
    for xp in stations:
        for yaw in yaws:
            v = axis_angle(UP, math.radians(yaw)) @ v0
            u = np.cross(UP, v)
            c = p + R @ np.array([xp, 0.0, 0.0])
            lu, lv = (own - c) @ u, (own - c) @ v
            under = np.abs(lv) <= G.PAD_HALF_W
            if under.sum() < 4:
                continue
            hi, lo = lu[under].max(), lu[under].min()
            du, dv = (own_d - c) @ u, (own_d - c) @ v
            ud = np.abs(dv) <= G.PAD_HALF_W
            e_hi = ud & (du >= hi - G.EDGE_TOL)
            e_lo = ud & (du <= lo + G.EDGE_TOL)
            if not e_hi.any() or not e_lo.any():
                continue
            grip = min(np.ptp(dv[e_hi]), np.ptp(dv[e_lo]))
            cc = c + u * 0.5 * (hi + lo)
            half = 0.5 * (hi - lo)
            z_low = max(TABLE_Z, float(own[under][:, 2].min()) - 0.0004)
            cc = cc + UP * (z_low + G.TIP_OVER + dz - cc[2])
            out.append(((finger_hits(P, cc, u, v, half), -grip), (cc, u, v, half), xp, yaw))
    return out


def pick14(env, pilot, extra, prm):
    """Key 1's tip-end pinch: of plan_pick14's options, the free one with the longest edge contact (at least grip_min),
    both its hover and pinch inside the joint limits; guarded descent, re-aim 12 mm above it, pinch."""
    dt = env.control_dt
    if "q7_ref" not in extra:
        ref_wrist(env, pilot, extra)
    p_s, q_s = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
    for _k in range(int(prm.get("t_rest", 2.0) / dt)):
        if max(float(np.linalg.norm(np1(pp.entity.get_dofs_velocity())[:3])) for pp in parts(env).values()) < 0.003:
            break
        yield pilot.action(p_s, q_s, prm.get("open_to", 0.03))
    stations = prm.get("pick_stations", (0.030, 0.028, 0.026, 0.024, 0.022, 0.020, 0.018, 0.016))
    yaws = prm.get("yaws", (0.0, 10.0, -10.0, 20.0, -20.0))
    f_guard = prm.get("f_guard", 3.0)
    grip_min = prm.get("grip_min", 0.005)
    tried = set()
    rec = {"tries": []}
    for _attempt in range(prm.get("pick_tries", 3)):
        pile_top = max(float(verts(p)[:, 2].max()) for p in parts(env).values())
        plans = plan_pick14(env, dense(env), stations, yaws)
        p_w, nw, _, _ = wall(env)
        h0 = unit(horiz(key1_pose(env)[1][:, 0]))
        psi_tow = math.atan2(float(np.cross(h0, -nw) @ UP), float(h0 @ (-nw)))
        cands = sorted([b for b in plans if b[0][0] == 0 and -b[0][1] >= grip_min], key=lambda b: b[0][1])
        opts = []
        for (score, (c, u, _v, half), xp, yaw) in cands[:prm.get("n_cands", 8)]:
            for sk in (1.0, -1.0):
                if (xp, yaw, sk) in tried:
                    continue
                q = pilot.quat_for(-UP, sk * u)
                gp = c + UP * pilot.tip_reach
                hover = np.array([gp[0], gp[1], pile_top + pilot.tip_reach + prm.get("safe", 0.04)])
                s_h = ik_near(env, pilot, hover, q, list(SEED_DOWN.values()))
                s_g = ik_near(env, pilot, gp, q, list(SEED_DOWN.values()))
                if s_h and s_g:
                    q7 = float(s_g[0][6])
                    q7_end = q7 - psi_tow
                    room = min(q7 - Q_LO[6], Q_HI[6] - q7, q7_end - Q_LO[6], Q_HI[6] - q7_end)
                    if prm.get("q7_hard") and room < prm.get("q7_margin", 0.25):
                        continue
                    opts.append((room < prm.get("q7_margin", 0.25), score[1], -room, xp, yaw, sk, q, c, u, half,
                                 hover, s_h[0]))
        if not opts:
            rec["tries"].append({"n_opts": 0, "n_free": len(cands),
                                 "best": [(b[2], b[3], b[0][0], round(-b[0][1] * 1e3, 1)) for b in
                                          sorted(plans, key=lambda b: b[0])[:6]]})
            return rec
        opts.sort(key=lambda o: (o[0], o[1], o[2]))
        _, sc1, _, xp, yaw, sk, q, c, u, half, hover, q_hover = opts[0]
        tried.add((xp, yaw, sk))
        g_open = 2.0 * (half + OPEN_CLEAR)
        gp = c + UP * pilot.tip_reach
        start, q_s = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
        up = np.array([start[0], start[1], max(start[2], hover[2])])
        yield from go(pilot, start, up, q_s, q_s, 0.6, gap=g_open)
        yield from jtrap17(env, pilot, q_hover, gap=g_open)
        yield from pilot.reach(hover, q, g_open, timeout=0.8)
        t = {"xp": xp, "yaw": yaw, "sk": sk, "half_mm": round(half * 1e3, 2), "grip_mm": round(-sc1 * 1e3, 1)}
        clear = np.array([gp[0], gp[1], max(gp[2] + 0.012, pile_top + pilot.tip_reach + prm.get("pile_clear", 0.008))])
        ok, at = yield from guarded(pilot, hover, clear, q, g_open, prm.get("v_fast", 0.03), f_guard)
        if ok and clear[2] > gp[2] + 0.012:
            ok, at = yield from guarded(pilot, clear, gp + UP * 0.012, q, g_open, prm.get("v_slow", 0.008), f_guard)
        t["fast_ok"] = ok
        if ok:
            again = {(b[2], b[3]): b for b in plan_pick14(env, dense(env), (xp,), (yaw,))}
            if (xp, yaw) in again:
                (s2, (c2, u2, v2, half2), _, _) = again[(xp, yaw)]
                t.update({"re_hits": s2[0], "shift_mm": round(float(np.linalg.norm(c2 - c)) * 1e3, 2)})
                if s2[0] == 0 and np.linalg.norm(c2 - c) < prm.get("reaim_max", 0.008):
                    c, half = c2, half2
                    q = pilot.quat_for(-UP, sk * u2 if float(u2 @ u) >= 0 else -sk * u2)
                    gp = c + UP * pilot.tip_reach
                    g_open = 2.0 * (half + OPEN_CLEAR)
                    yield from go(pilot, at, gp + UP * 0.012, pilot.last_q, q, 0.5, gap=g_open)
                    ok, at = yield from guarded(pilot, gp + UP * 0.012, gp, q, g_open, prm.get("v_slow", 0.008),
                                                f_guard)
                else:
                    ok = False
            else:
                ok = False
        t.update({"ok": ok, "hf": round(hf(pilot), 2), "ff": ff(pilot)})
        rec["tries"].append(t)
        if not ok:
            up = np.asarray(pilot.last_p) + UP * 0.02
            yield from go(pilot, pilot.last_p, up, pilot.last_q, pilot.last_q, 0.8, gap=g_open)
            continue
        yield from close_on_key(pilot, gp, q, g_open, prm.get("squeeze", 3.0), hold=0.15)
        p = gp + pilot.bias
        pilot.bias = np.zeros(3)
        fl = _finger_forces(pilot)
        rec.update({"xp": xp, "yaw": yaw, "sk": sk, "grip_ff": [round(x, 2) for x in fl],
                    "gap_mm": round(pilot.gap_now() * 1e3, 2)})
        kp, R = key1_pose(env)
        rel = R.T @ (c - kp)
        rel[2] = 0.0
        extra.update({"pick_p": p, "pick_q": q, "pick_F": prm.get("hold_n", 3.0), "rel": rel, "pick_xp": xp})
        rec["held"] = bool(min(fl) > 0.5)
        if rec["held"]:
            return rec
        extra.pop("rel", None)
        p_now = np.asarray(pilot.last_p)
        yield from go(pilot, p_now, p_now, pilot.last_q, pilot.last_q, 0.3, gap=g_open)
        yield from go(pilot, p_now, p_now + UP * 0.02, pilot.last_q, pilot.last_q, 0.8, gap=g_open)
    return rec


# ── the other parts' pinches, the cover, contacts; the back half's guard ─────────────────────────────────────────


def part_axis(env, tok):
    """A part's long axis in the horizontal plane, pointing from its end nearer the ring's centre to the far end,
    its centre, and its half length along it (from its hulls' vertices)."""
    V = verts(parts(env)[tok])
    c = V.mean(0)
    H = (V - c)[:, :2]
    w, E = np.linalg.eigh(H.T @ H)
    a = np.array([E[0, 1], E[1, 1], 0.0])
    s = (V - c) @ a
    rc = np1(env.ring_pose()[0])
    if float((rc - c) @ a) > 0:
        a, s = -a, -s
    return unit(a), c, float(s.max())


def plan_pick_part(env, tok, D, stations, yaws, dz=0.0005):
    """plan_pick14 for any part: stations measured along part_axis from its centre (positive towards its far end)."""
    part = parts(env)[tok]
    hulls = G._hulls(part)
    own = np.concatenate(hulls)
    own_d = np.concatenate([surface_points(H, 0.0008) for H in hulls])
    a, cen, half_len = part_axis(env, tok)
    P = np.concatenate(list(D.values()) + [scene_points(env, cen, 0.1)])
    out = []
    for xp in stations:
        for yaw in yaws:
            v = axis_angle(UP, math.radians(yaw)) @ a
            u = np.cross(UP, v)
            c = cen + a * xp
            lu, lv = (own - c) @ u, (own - c) @ v
            under = np.abs(lv) <= G.PAD_HALF_W
            if under.sum() < 4:
                continue
            hi, lo = lu[under].max(), lu[under].min()
            du, dv = (own_d - c) @ u, (own_d - c) @ v
            ud = np.abs(dv) <= G.PAD_HALF_W
            e_hi = ud & (du >= hi - G.EDGE_TOL)
            e_lo = ud & (du <= lo + G.EDGE_TOL)
            if not e_hi.any() or not e_lo.any():
                continue
            grip = min(np.ptp(dv[e_hi]), np.ptp(dv[e_lo]))
            cc = c + u * 0.5 * (hi + lo)
            half = 0.5 * (hi - lo)
            z_low = max(TABLE_Z, float(own[under][:, 2].min()) - 0.0004)
            cc = cc + UP * (z_low + G.TIP_OVER + dz - cc[2])
            out.append(((finger_hits(P, cc, u, v, half), -grip), (cc, u, v, half), xp, yaw))
    return out


def cover15(env, x_lo=0.004, y_half=0.006):
    """{part: how many of its vertices lie over key 1's blade from x_lo to its tip (key 1's frame, above its
    mid-plane, |y| < y_half)}."""
    kp, R = key1_pose(env)
    s = 1.0 if R[2, 2] >= 0 else -1.0
    out = {}
    for tok, p in parts(env).items():
        if tok == "key1":
            continue
        L = (verts(p) - kp) @ R
        m = (L[:, 0] > x_lo) & (L[:, 0] < 0.026) & (np.abs(L[:, 1]) < y_half) & (L[:, 2] * s > 0)
        if m.any():
            out[tok] = int(m.sum())
    return out


def sweep15(env, pilot, extra, prm):
    """When no tip-end pinch of key 1 is free: the closed fingers, their width along key 1, come down beside its
    blade's tip end on the side whose finger volume is free and sweep across it sweep_over above its top, pushing
    what lies on it (or against its far edge) off that side; rise."""
    stations = prm.get("pick_stations", (0.030, 0.028, 0.026, 0.024, 0.022, 0.020, 0.018, 0.016))
    yaws = prm.get("yaws", (0.0, 10.0, -10.0, 20.0, -20.0))
    D = dense(env)
    free = [b for b in plan_pick14(env, D, stations, yaws) if b[0][0] == 0 and -b[0][1] >= prm.get("grip_min", 0.005)]
    rec = {"free_before": len(free), "cover": cover15(env)}
    if free:
        rec["skip"] = True
        return rec
    kp, R = key1_pose(env)
    x0, x1 = prm.get("sweep_x", (0.006, 0.024))
    xm = 0.5 * (x0 + x1)
    a = unit(horiz(R[:, 0]))
    b = np.cross(UP, a)
    L = (verts(env.key) - kp) @ R
    V = verts(env.key)
    m = (L[:, 0] > x0 - 0.008) & (L[:, 0] < x1 + 0.008)
    z_s = float(V[m, 2].max()) + prm.get("sweep_over", 0.0015)
    c_mid = kp + R @ np.array([xm, 0.0, 0.0])
    c_mid[2] = z_s
    half_k = float(np.abs(L[m, 1]).max())
    P = np.concatenate(list(D.values()) + [scene_points(env, c_mid, 0.1)])
    gap = prm.get("sweep_gap", 0.004)
    off = half_k + prm.get("sweep_start", 0.012)
    opts = []
    for side in (1.0, -1.0):
        c0 = c_mid - b * side * off
        opts.append((finger_hits(P, c0, b, a, 0.5 * gap), side, c0))
    opts.sort(key=lambda o: o[0])
    hits, side, c0 = opts[0]
    rec.update({"side": side, "start_hits": hits, "z_s_mm": round((z_s - TABLE_Z) * 1e3, 1)})
    if hits > prm.get("sweep_hits_max", 0):
        rec["fail"] = "no free start"
        return rec
    g0 = c0 + UP * pilot.tip_reach
    c1 = c_mid + b * side * (half_k + prm.get("sweep_past", 0.022))
    g1 = c1 + UP * pilot.tip_reach
    hover = g0 + UP * prm.get("sweep_hover", 0.04)
    q, q_hover = None, None
    for sk in (1.0, -1.0):
        qq = pilot.quat_for(-UP, sk * b)
        s_h = ik_near(env, pilot, hover, qq, list(SEED_DOWN.values()))
        if s_h and ik_near(env, pilot, g0, qq, list(SEED_DOWN.values())) and ik_near(env, pilot, g1, qq,
                                                                                     list(SEED_DOWN.values())):
            q, q_hover = qq, s_h[0]
            break
    if q is None:
        rec["fail"] = "no sweep IK"
        return rec
    start = np.asarray(pilot.last_p)
    up = np.array([start[0], start[1], max(start[2], hover[2])])
    yield from go(pilot, start, up, pilot.last_q, pilot.last_q, 0.5, gap=gap)
    yield from jtrap17(env, pilot, q_hover, gap=gap)
    yield from pilot.reach(hover, q, gap, timeout=0.8)
    ok, at = yield from guarded(pilot, hover, g0, q, gap, prm.get("v_slow", 0.01), prm.get("f_guard", 3.0))
    rec["down_ok"] = ok
    if ok:
        ok, at = yield from guarded(pilot, g0, g1, q, gap, prm.get("v_sweep", 0.01), prm.get("f_sweep", 6.0))
        rec["sweep_ok"] = ok
    yield from go(pilot, at, at + UP * 0.04, q, q, 0.6, gap=gap)
    for _k in range(int(0.5 / env.control_dt)):
        yield pilot.action(at + UP * 0.04, q, gap)
    free = [b for b in plan_pick14(env, dense(env), stations, yaws) if b[0][0] == 0 and -b[0][1] >= prm.get("grip_min",
                                                                                                            0.005)]
    kp2, R2 = key1_pose(env)
    rec.update({"free_after": len(free), "cover_after": cover15(env), "key1_moved_mm": round(float(
        np.linalg.norm(kp2 - kp)) * 1e3, 1), "peak": round(float(np1(env._peak_force)[0]), 2)})
    return rec


def _gnames(env):
    if getattr(env, "_c03_gnames", None) is None:
        ents = [(t, p.entity) for t, p in env.keychain.items()] + [("ring", env.ring.entity), ("door", env.door.entity)]
        ents += [("table", env.arena.table_ent), ("arm", env.robot.arm_ent), ("hand", env.robot.hand_ent)]
        env._c03_gnames = {g.idx: (f"{lab}:{g.link.name}" if lab in ("arm", "hand", "door") else lab)
                           for lab, e in ents for g in e.geoms}
    return env._c03_gnames


def contacts15(env, top=8, who=("arm:", "hand:", "key1")):
    """The contacts now involving who, summed per pair of owners, the largest first: [(pair, N, worst point mm)]."""
    names = _gnames(env)
    c = env.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
    ga, gb = np1(c["geom_a"]).ravel().astype(int), np1(c["geom_b"]).ravel().astype(int)
    f = np1(c["force"]).reshape(-1, 3)
    pos = np1(c["position"]).reshape(-1, 3)
    out = {}
    for i in range(len(ga)):
        pair = sorted((names.get(int(ga[i]), "?"), names.get(int(gb[i]), "?")))
        if any(n.startswith(who) for n in pair):
            k = " / ".join(pair)
            fi = float(np.linalg.norm(f[i]))
            tot, best, at = out.get(k, (0.0, 0.0, None))
            out[k] = (tot + fi, max(best, fi), (pos[i] * 1e3).round(1).tolist() if fi >= best else at)
    return [(k, round(v[0], 2), v[2]) for k, v in sorted(out.items(), key=lambda kv: -kv[1][0])[:top]]


def key1_grip(env):
    """The contact force between key 1 and each finger (left, right; pads and frames together, N)."""
    if getattr(env, "_c03_grip_ids", None) is None:
        names = _gnames(env)
        env._c03_grip_ids = ({i for i, n in names.items() if n == "key1"},
                             {i for i, n in names.items() if n.startswith("hand:") and "left" in n},
                             {i for i, n in names.items() if n.startswith("hand:") and "right" in n})
    k1, lf, rf = env._c03_grip_ids
    c = env.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
    ga, gb = np1(c["geom_a"]).ravel().astype(int), np1(c["geom_b"]).ravel().astype(int)
    f = np.linalg.norm(np1(c["force"]).reshape(-1, 3), axis=1)
    out = [0.0, 0.0]
    for i in range(len(ga)):
        a, b = int(ga[i]), int(gb[i])
        other = b if a in k1 else (a if b in k1 else None)
        if other is not None:
            if other in lf:
                out[0] += float(f[i])
            elif other in rf:
                out[1] += float(f[i])
    return out


def guard15(env, pilot, gen, held=False, prm=None):
    """gen's actions (a stage), stopped when the wrist's 10 ms force passes guard_n or, with held, when key 1 is no
    longer held (the weaker finger's force on key 1 under pad_min for lost_n steps running, or key 1's pose in the hand
    lost_mm or lost_deg off its pose at the start); then the hand holds where it is measured and rises 30 mm in 1.5 s.
    Returns (the stage's result, None) or (None, why)."""
    prm = prm or {}
    guard_n = prm.get("guard_n", 30.0)
    base = float(np1(env._peak_force)[0])
    ref = kih(env, pilot) if held else None
    pilot._c03_release = False
    low, why = 0, None
    check, L, k_l = prm.get("goal_check", True), None, 0
    while why is None:
        try:
            a = next(gen)
        except StopIteration as e:
            return e.value, None
        except Exception as e:
            if not isinstance(e, PlanFail):
                raise
            why = f"plan: {e}"
            break
        if check:
            # the commanded pose's hand points (measured in the grasp frame every 10 steps) against the table and
            # the door's frame and leaf: a goal past them is not executed
            if L is None or k_l % 10 == 0:
                L = local_pts(env, pilot)
            k_l += 1
            # where the grasp point is meant to go: the command with the admittance offset (the trim only cancels
            # the arm's tracking error, so it is left out)
            p_c = np.asarray(pilot.last_p, float) + pilot.bias
            c = check16(env, [(p_c, np.asarray(pilot.last_q, float))], L, prm.get("goal_table", -0.0003),
                        prm.get("goal_door", -0.0005))
            if not c["ok"]:
                why = f"goal not clear ({c['z_min_mm']} mm over the table, {c['door_hits']} points in the door)"
                break
        yield a
        peak = float(np1(env._peak_force)[0])
        arm_f, arm_link = arm_now(env)
        if peak > max(guard_n, base):
            why = f"wrist 10 ms force {peak:.1f} N"
        elif arm_f > guard_n:
            why = f"arm link {arm_link} 10 ms force {arm_f:.1f} N"
        elif held and not getattr(pilot, "_c03_release", False):
            low = low + 1 if min(key1_grip(env)) < prm.get("pad_min", 0.2) else 0
            p_k, R_k = kih(env, pilot)
            d = float(np.linalg.norm(p_k - ref[0]))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(R_k @ ref[1].T)) - 1.0)))))
            if low >= prm.get("lost_n", 5):
                why = "key 1 not held (finger forces)"
            elif d > prm.get("lost_mm", 6.0) * 1e-3 or ang > prm.get("lost_deg", 25.0):
                why = f"key 1 moved in the hand ({d * 1e3:.1f} mm, {ang:.0f} deg)"
    gen.close()
    g, q, gap = pilot.grasp_now(), np.asarray(pilot._wrist()[1], float), pilot.gap_now()
    pilot.bias = np.zeros(3)
    pilot.trim = np.zeros(3)
    n = int(1.5 / env.control_dt)
    for k in range(n):
        yield pilot.action(g + UP * 0.03 * smooth((k + 1) / n), q, gap)
    return None, why


# ── the door's boxes, the hand's points, leg checks ──────────────────────────────────────────────────────────────


def door_boxes(env, links=("frame", "leaf")):
    """The door's frame and leaf geoms as boxes in their link's frame (an open leaf's box turns with it):
    [(link origin, link rotation, lo, hi)]."""
    out = []
    for name in links:
        try:
            link = env.door.entity.get_link(name)
        except Exception:
            continue
        p, R = np1(link.get_pos()), quat_to_mat(np1(link.get_quat()))
        for g in link.geoms:
            V = (np1(g.get_verts()).reshape(-1, 3) - p) @ R
            out.append((p, R, V.min(0), V.max(0)))
    return out


def in_boxes(W, boxes, clear):
    """How many of the points W lie within clear of (or inside) the boxes (door_boxes)."""
    n = 0
    for p, R, lo, hi in boxes:
        Wl = (W - p) @ R
        n += int((np.all(Wl > lo - clear, axis=1) & np.all(Wl < hi + clear, axis=1)).sum())
    return n


def local_pts(env, pilot, key=False):
    """The hand's collision vertices (key: key 1's) in the grasp frame now."""
    gp = pilot.grasp_now()
    Rw = quat_to_mat(pilot._wrist()[1])
    if key:
        P = verts(env.key)
    else:
        P = np.concatenate([np1(g.get_verts()).reshape(-1, 3) for link in env.robot.hand_ent.links
                            for g in link.geoms])
    return (P - gp) @ Rw


def check16(env, poses, L, table_clear, door_clear):
    """L's points (grasp frame) at each planned grasp pose (p, q): their lowest point over the table and the points
    within door_clear of (or inside) the door's frame and leaf boxes."""
    boxes = door_boxes(env)
    z_min, hits, first = 9.0, 0, None
    for i, (p, q) in enumerate(poses):
        W = np.asarray(p, float) + L @ quat_to_mat(q).T
        z_min = min(z_min, float(W[:, 2].min()) - TABLE_Z)
        h = in_boxes(W, boxes, door_clear)
        if h:
            hits += h
            first = i if first is None else first
    return {"ok": bool(z_min >= table_clear and hits == 0), "z_min_mm": round(z_min * 1e3, 2), "door_hits": hits,
            "first_hit": first}


def slerp(q0, q1, f):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(q0 @ q1)
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + (q1 - q0) * f
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1.0 - f) * th) * q0 + math.sin(f * th) * q1) / math.sin(th)


def segment(p0, q0, p1, q1, n):
    return [(np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * smooth((k + 1) / n),
             slerp(q0, q1, smooth((k + 1) / n)))
            for k in range(n)]


# ── the arm's clearance on joint paths; the unwind to the knob ───────────────────────────────────────────────────


class PlanFail(Exception):
    """A planned motion that does not clear its check: the stage stops there (guard15 backs off)."""


def arm_pts(env, skip=("link0", "link1", "link2"), n_max=400):
    """The arm links' collision vertices (at most n_max a link) in their own frames: not the gripper's links nor
    the base's."""
    arm = env.robot.arm_ent
    same = getattr(env.robot, "hand_ent", None) is arm
    hand_names = set(getattr(env.robot.gripper, "link_names", ()) or ()) if same else set()
    out = []
    for link in arm.links:
        if link.name in skip or link.name in hand_names or not link.geoms:
            continue
        P = np.concatenate([np1(g.get_verts()).reshape(-1, 3) for g in link.geoms])
        if len(P) > n_max:
            P = P[np.linspace(0, len(P) - 1, n_max).astype(int)]
        p, R = np1(link.get_pos()), quat_to_mat(np1(link.get_quat()))
        out.append((link.name, link.idx_local, (P - p) @ R))
    return out


def arm_check(env, qs, AP, door_clear=0.005, table_clear=0.005):
    """The arm links' points AP at the joint vectors qs: their lowest point over the table and the points within
    door_clear of (or inside) the door's frame and leaf boxes, by link."""
    arm = env.robot.arm_ent
    boxes = door_boxes(env)
    z_min, hits = 9.0, {}
    for q in qs:
        pos, quat = arm.forward_kinematics(torch.tensor(np.asarray(q, float), dtype=torch.float32))
        pos, quat = np.asarray(pos.cpu()).reshape(-1, 3), np.asarray(quat.cpu()).reshape(-1, 4)
        for name, i, L in AP:
            W = pos[i] + L @ quat_to_mat(quat[i]).T
            z_min = min(z_min, float(W[:, 2].min()) - TABLE_Z)
            h = in_boxes(W, boxes, door_clear)
            if h:
                hits[name] = hits.get(name, 0) + h
    return {"ok": bool(z_min >= table_clear and not hits), "z_min_mm": round(z_min * 1e3, 1), "hits": hits}


def pile_box(env, margin=0.02):
    """The parts' footprint (xy, grown by margin) and their top (m)."""
    P = np.concatenate([verts(p) for p in parts(env).values()])
    return P[:, :2].min(0) - margin, P[:, :2].max(0) + margin, float(P[:, 2].max())


def path_low(env, pilot, qs, L):
    """The hand's lowest clearance (its points L, grasp frame) at the FK poses of the joint vectors qs: over the
    table, and over the parts' top where it is over their footprint (m)."""
    lo, hi, top = pile_box(env)
    worst = 9.0
    for q in qs:
        g, qq = fk_grasp(env, pilot, q)
        W = g + L @ quat_to_mat(qq).T
        worst = min(worst, float(W[:, 2].min()) - TABLE_Z)
        m = np.all((W[:, :2] >= lo) & (W[:, :2] <= hi), axis=1)
        if m.any():
            worst = min(worst, float(W[m, 2].min()) - top)
    return worst


def jtrap17(env, pilot, q1, gap=None, F=None, rec=None, clear=0.01):
    """jtrap with its joint path's FK poses checked first: where the hand would come within clear of the table or of the
    parts' top, or within 2 mm of the door's frame and leaf, both ends are raised (straight up, IK near them) by the
    shortfall and checked again; the hand then rises to the raised start, takes the joint path, and comes straight down
    to q1's pose."""
    L = local_pts(env, pilot)
    AP = arm_pts(env)
    q0 = q_arm(env)
    g0, qq0 = fk_grasp(env, pilot, q0)
    g1, qq1 = fk_grasp(env, pilot, q1)
    rise, qa, qb, ok = 0.0, q0, q1, False
    for _ in range(5):
        qs = [qa + (qb - qa) * f for f in np.linspace(0.0, 1.0, 25)]
        low = path_low(env, pilot, qs, L)
        door = check16(env, [fk_grasp(env, pilot, q) for q in qs], L, -1.0, 0.002)
        a_c = arm_check(env, qs, AP)
        if low >= clear and door["ok"] and a_c["ok"]:
            ok = True
            break
        rise += max(clear - low + 0.005, 0.0 if (door["ok"] and a_c["ok"]) else 0.02)
        sa, ea, ra = ik(env, pilot, g0 + UP * rise, qq0, q0)
        sb, eb, rb = ik(env, pilot, g1 + UP * rise, qq1, q1)
        if max(ea, eb) > 1e-3 or max(ra, rb) > 1e-2:
            break
        qa, qb = sa, sb
    if rec is not None:
        rec["jtrap_rise_mm"] = round(rise * 1e3, 1)
    if not ok:
        raise PlanFail(f"joint path not clear (hand {low * 1e3:.1f} mm over the table or pile, door {door['door_hits']}"
                       f" points, arm {a_c})")
    gp = (lambda: servo_gap(pilot, F)) if F else (lambda: gap)
    if rise > 0.0:
        n = max(2, int(rise / 0.05 / env.control_dt))
        for k in range(n):
            yield pilot.action(g0 + UP * rise * smooth((k + 1) / n), qq0, gp())
    yield from jtrap(env, pilot, qb, gap=gap, F=F, rec=rec)
    if rise > 0.0:
        n = max(2, int(rise / 0.05 / env.control_dt))
        for k in range(n):
            yield pilot.action(g1 + UP * rise * (1.0 - smooth((k + 1) / n)), qq1, gp())


def unwind18(env, pilot, extra, prm):
    """Before the doorknob expert: open, straight up unwind_up, then to the expert's hover pose over the knob along a
    joint path (jtrap17: checked, raised over what it would hit) to the IK solution nearest the home posture, so that
    the wrist unwinds back through its range (a Cartesian move there can run joint 7 into its limit)."""
    knob = env.door.entity.get_link("knob")
    spindle, z_up = np1(knob.get_pos()), quat_to_mat(np1(knob.get_quat()))[:, 2]
    grip = np1(env.knob_point())
    lift = max(0.0, leaf_top_d(env, spindle, z_up, K.HOUSING_R) + K.CLEAR + pilot.tip_reach - float(grip @ z_up))
    grip = grip + z_up * lift
    c_home = quat_to_mat(pilot.origin_q) @ pilot.closing_w
    c_home = c_home - z_up * float(c_home @ z_up)
    q0 = pilot.quat_for(-z_up, axis_angle(z_up, K.YAW0) @ unit(c_home))
    above = grip + z_up * K.HOVER
    g_open = min(pilot.max_gap, float(np1(env.knob_diameter()).reshape(-1)[0]) + K.GAP_MARGIN)
    p_now, q_now = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
    up = p_now + UP * prm.get("unwind_up", 0.04)
    yield from go(pilot, p_now, up, q_now, q_now, 0.8, gap=g_open)
    q_home = np1(env.robot.arm_ctrl._full_qpos_template(1))[:7].astype(np.float64)
    sols = ik_near(env, pilot, above, q0, [q_home] + [np.asarray(s) for s in SEED_DOWN.values()])
    rec = {}
    if not sols:
        rec["fail"] = "no IK over the knob"
        return rec
    q1 = min(sols, key=lambda s: float(np.abs(s - q_home).max()))
    rec["q7_from_to"] = [round(float(q_arm(env)[6]), 2), round(float(q1[6]), 2)]
    yield from jtrap17(env, pilot, q1, gap=g_open, rec=rec)
    yield from pilot.reach(above, q0, g_open, timeout=1.0)
    rec.update({"err_mm": round(float(np.linalg.norm(pilot.grasp_now() - above)) * 1e3, 2),
                "rot_deg": round(math.degrees(pilot.rot_err(q0)), 2)})
    return rec


# ── the arm controller's IK: leg checks and the IK guard ─────────────────────────────────────────────────────────


DQ_MAX = 0.04


class CtrlIK:
    """The arm controller's Mink solve on a private state."""

    def __init__(self, env):
        c = env.robot.arm_ctrl
        self.c, self.be = c, c._backend
        self.st = self.be._make_state(self.be._mujoco_model, self.be._end_link_name)
        self.idx = list(self.be.dofs_idx)

    def start(self):
        live = self.be._states[0].posture_target_q if self.be._states else None
        self.st.posture_target_q = None if live is None else np.array(live, float).copy()
        return np1(self.c._full_qpos_template(1)).astype(float)

    def run(self, pilot, qf, poses):
        gw, off = pilot.grasp_w, pilot.bias + pilot.trim
        lever = float(np.linalg.norm(gw))
        qf, qs, lags = np.array(qf, float), [], []
        for g, R in poses:
            R = np.asarray(R, float)
            q = self.be._solve_single_target(
                state=self.st, q_init_row=torch.as_tensor(qf.copy()),
                pos_tgt_row=torch.as_tensor(np.asarray(g, float) + off - R @ gw), rot_tgt_row=torch.as_tensor(R),
                iterations=self.c.mink_substeps, integration_dt=self.c._integration_dt, posture_target_row=None,
                hold=False)
            qf[self.idx] = np.asarray(q, float).reshape(-1)[:len(self.idx)]
            cf = self.st.configuration
            lags.append(float(np.linalg.norm(self.st.position_task.compute_error(cf)[:3]))
                        + lever * float(np.linalg.norm(self.st.orientation_task.compute_error(cf)[3:])))
            qs.append(qf[self.idx[:7]].copy())
        return qf, qs, lags


def ctrl_ik(env):
    ik = getattr(env, "_c03_ctrl_ik", None)
    if ik is None or ik.be is not env.robot.arm_ctrl._backend:
        ik = env._c03_ctrl_ik = CtrlIK(env)
    return ik


def _door_geo(env):
    """Every door link's geoms as boxes in their link's frame (fixed): [(link, lo (B, 3), hi (B, 3))], cached."""
    geo = getattr(env, "_c03_door_geo", None)
    if geo is None:
        geo = []
        for link in env.door.entity.links:
            p, R = np1(link.get_pos()), quat_to_mat(np1(link.get_quat()))
            lo, hi = [], []
            for g in link.geoms:
                V = (np1(g.get_verts()).reshape(-1, 3) - p) @ R
                lo.append(V.min(0))
                hi.append(V.max(0))
            if lo:
                geo.append((link, np.asarray(lo), np.asarray(hi)))
        env._c03_door_geo = geo
    return geo


def door_all_boxes(env):
    """Every door link's geom boxes at the links' poses now: [(link origin, link rotation, lo (B, 3), hi (B, 3))]."""
    return [(np1(link.get_pos()), quat_to_mat(np1(link.get_quat())), lo, hi) for link, lo, hi in _door_geo(env)]


def box_clear(W, boxes):
    """The least distance from the points W to the boxes (0 inside)."""
    best = math.inf
    for p, R, lo, hi in boxes:
        Wl = ((W - p) @ R)[:, None, :]
        d = np.maximum(np.maximum(lo[None] - Wl, Wl - hi[None]), 0.0)
        best = min(best, float(np.sqrt((d * d).sum(2)).min()))
    return best


def check_leg(env, pilot, poses, L_h, arm_clear=0.03, hand_door=0.03, hand_table=0.003, arm_table=0.01,
              every=3, lag_max=0.004, hand_skip_door=False, q_from=None, dq_max=None):
    """poses: [(grasp point, wrist quaternion)] one per control step.  The controller's IK stepped along them from
    the measured joints (or q_from, CtrlIK.start's full vector): the joints' least margin, the grasp point's
    predicted lag, the arm links' (link3-link7) and the hand's (L_h, grasp frame) clearance from the door's boxes
    and the table at every few steps; with dq_max (default DQ_MAX), the largest joint change from one step's
    solve to the next (rad; the real controller, which solves from the measured joints, loses the path where a
    joint must move near its 0.05 rad step cap).  Returns (ok, record, the full joint vector after)."""
    ik = ctrl_ik(env)
    q0 = ik.start() if q_from is None else np.array(q_from, float)
    qf, qs, lags = ik.run(pilot, q0, [(g, quat_to_mat(q)) for g, q in poses])
    AP = getattr(env, "_c03_arm_pts", None)
    if AP is None:
        AP = env._c03_arm_pts = arm_pts(env, skip=("link0", "link1", "link2"), n_max=250)
    boxes = door_all_boxes(env)
    arm = env.robot.arm_ent
    worst = {"arm_door": math.inf, "arm_table": math.inf, "hand_door": math.inf, "hand_table": math.inf}
    who = None
    idx = sorted(set(list(range(0, len(qs), every)) + [len(qs) - 1]))
    for i in idx:
        pos, quat = arm.forward_kinematics(torch.tensor(np.asarray(qs[i], float), dtype=torch.float32))
        pos, quat = np.asarray(pos.cpu()).reshape(-1, 3), np.asarray(quat.cpu()).reshape(-1, 4)
        for name, li, L in AP:
            W = pos[li] + L @ quat_to_mat(quat[li]).T
            dd = box_clear(W, boxes)
            if dd < worst["arm_door"]:
                worst["arm_door"], who = dd, name
            worst["arm_table"] = min(worst["arm_table"], float(W[:, 2].min()) - TABLE_Z)
        g, q = poses[i]
        Wh = np.asarray(g, float) + L_h @ quat_to_mat(q).T
        if not hand_skip_door:
            worst["hand_door"] = min(worst["hand_door"], box_clear(Wh, boxes))
        worst["hand_table"] = min(worst["hand_table"], float(Wh[:, 2].min()) - TABLE_Z)
    q_lo, q_hi = np.asarray(Q_LO), np.asarray(Q_HI)
    marg = min(float(np.minimum(np.asarray(q) - q_lo, q_hi - np.asarray(q))[:6].min()) for q in qs)
    marg7 = min(float(min(q[6] - q_lo[6], q_hi[6] - q[6])) for q in qs)
    rec = {k: round(v * 1e3, 1) for k, v in worst.items() if v < math.inf}
    dq = float(np.abs(np.diff(np.asarray(qs, float), axis=0)).max()) if len(qs) > 1 else 0.0
    dq_lim = DQ_MAX if dq_max is None else dq_max
    rec.update({"arm_who": who, "lag_mm": round(max(lags) * 1e3, 2), "margin": round(marg, 3),
                "margin7": round(marg7, 3), "n": len(poses), "dq_max": round(dq, 3)})
    why = [k for k, bad in (("arm_door", worst["arm_door"] < arm_clear), ("arm_table", worst["arm_table"] < arm_table),
                            ("hand_table", worst["hand_table"] < hand_table),
                            ("hand_door", not hand_skip_door and worst["hand_door"] < hand_door),
                            ("lag", max(lags) > lag_max), ("joints", marg <= 0.05), ("joint7", marg7 <= 0.02),
                            ("joint_speed", dq_lim is not None and dq > dq_lim)) if bad]
    ok = not why
    rec["ok"] = bool(ok)
    if why:
        rec["why"] = why
    return ok, rec, qf


HAND_DOOR = {"knob": None}


def _clear_now(env, AP, boxes, q, L_h, g, quat):
    arm = env.robot.arm_ent
    pos, qq = arm.forward_kinematics(torch.tensor(np.asarray(q, float), dtype=torch.float32))
    pos, qq = np.asarray(pos.cpu()).reshape(-1, 3), np.asarray(qq.cpu()).reshape(-1, 4)
    best, who, low = math.inf, None, math.inf
    for name, li, L in AP:
        W = pos[li] + L @ quat_to_mat(qq[li]).T
        d = box_clear(W, boxes)
        if d < best:
            best, who = d, name
        low = min(low, float(W[:, 2].min()) - TABLE_Z)
    Wh = np.asarray(g, float) + L_h @ quat_to_mat(quat).T
    return best, who, low, box_clear(Wh, boxes)


def ikguard(env, pilot, gen, name, prm):
    """Every action of the stage gen checked before it is sent: the controller's IK one step from the measured joints to
    the commanded grasp pose; at the joints it predicts, the arm links (link3-link7) at least ik_arm_clear from every
    door link's boxes and ik_arm_table over the table, the hand at least the stage's HAND_DOOR (default ik_hand_door)
    from the door (the door's boxes where its links are at each action).  Where an action is not, the stage stops there
    (the action not sent) with a fail.  The stage's record gets the least clearances seen ("ikg")."""
    ik = ctrl_ik(env)
    AP = getattr(env, "_c03_arm_pts", None)
    if AP is None:
        AP = env._c03_arm_pts = arm_pts(env, skip=("link0", "link1", "link2"), n_max=250)
    L_h, k = None, 0
    arm_clear, arm_table = prm.get("ik_arm_clear", 0.03), prm.get("ik_arm_table", 0.01)
    hd = HAND_DOOR.get(name, prm.get("ik_hand_door", 0.001))
    j_marg = prm.get("ik_joint_margin", 0.02)
    q_lo, q_hi = np.asarray(Q_LO, float), np.asarray(Q_HI, float)
    seen = {"arm_door_mm": math.inf, "arm_who": None, "arm_table_mm": math.inf, "hand_door_mm": math.inf,
            "margin_mrad": math.inf, "n": 0}
    while True:
        try:
            act = next(gen)
        except StopIteration as e:
            res = e.value
            if isinstance(res, dict):
                res["ikg"] = {kk: (round(v, 1) if isinstance(v, float) and v < math.inf else v)
                              for kk, v in seen.items()}
            return res
        boxes = door_all_boxes(env)
        if L_h is None or k % 10 == 0:
            L_h = local_pts(env, pilot)         # the hand's points in the grasp frame (the fingers move)
        k += 1
        g, qt = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
        _, qs, _ = ik.run(pilot, ik.start(), [(g, quat_to_mat(qt))])
        # the hand where it is meant to go: the command with the admittance offset (as guard15's goal check)
        d_arm, who, low, d_hand = _clear_now(env, AP, boxes, qs[-1], L_h, g + pilot.bias, qt)
        seen["n"] += 1
        if d_arm * 1e3 < seen["arm_door_mm"]:
            seen["arm_door_mm"], seen["arm_who"] = d_arm * 1e3, who
        seen["arm_table_mm"] = min(seen["arm_table_mm"], low * 1e3)
        seen["hand_door_mm"] = min(seen["hand_door_mm"], d_hand * 1e3)
        m_j = np.minimum(np.asarray(qs[-1], float) - q_lo, q_hi - np.asarray(qs[-1], float))
        seen["margin_mrad"] = min(seen["margin_mrad"], float(m_j.min()) * 1e3)
        bad = None
        if float(m_j.min()) < j_marg:
            bad = f"joint {int(np.argmin(m_j)) + 1} {float(m_j.min()):.3f} rad from its limit"
        elif d_arm < arm_clear:
            bad = f"{who} {d_arm * 1e3:.0f} mm from the door"
        elif low < arm_table:
            bad = f"arm {low * 1e3:.0f} mm over the table"
        elif hd is not None and d_hand < hd:
            bad = f"hand {d_hand * 1e3:.1f} mm from the door"
        if bad:
            return {"fail": "ik guard: " + bad, "ikg": {kk: (round(v, 1) if isinstance(v, float) else v)
                                                        for kk, v in seen.items()}}
        yield act


# ── the lost-path guard ──────────────────────────────────────────────────────────────────────────────────────────


LAG_STOP = 0.02     # the grasp point this far (m) off its command (bias and trim included) stops the stage


LAG_HOLD = 1.0      # then the measured pose is held this long (s), the fingers as last commanded


def lag_now(pilot):
    """The grasp point's distance (m) from its command, the command's bias and trim included."""
    return float(np.linalg.norm(pilot.grasp_now() - pilot.last_p - pilot.bias - pilot.trim))


def guard(env, pilot, gen, prm=None):
    """Every action of the stage gen sent as it is; after each step the hand checked: once its grasp point is more
    than lag_stop off the command, plus whatever a stage that leads the hand on purpose (a push past a contact) has
    declared in pilot._c03_lag_allow (m) for the time it does, the stage is closed there, the measured pose is held
    lag_hold s with the fingers as last commanded, and the stage returns a fail.  The stage's own result (a dict)
    gets the largest lag seen ("lag_max_mm")."""
    prm = prm or {}
    lag_stop, hold_s = prm.get("lag_stop", LAG_STOP), prm.get("lag_hold", LAG_HOLD)
    pilot._c03_lag_allow = 0.0
    last, worst = None, 0.0
    while True:
        if last is not None:
            lag = lag_now(pilot)
            worst = max(worst, lag)
            allow = float(getattr(pilot, "_c03_lag_allow", 0.0) or 0.0)
            if lag > lag_stop + allow:
                gen.close()
                pilot._c03_lag_allow = 0.0
                res = {"fail": "the arm lost its path (%.0f mm off it)" % (lag * 1e3),
                       "lost": {"lag_mm": round(lag * 1e3, 1), "allow_mm": round(allow * 1e3, 1),
                                "at": np.round(pilot.grasp_now(), 4).tolist(),
                                "cmd": np.round(np.asarray(pilot.last_p, float), 4).tolist()}}
                p_h = pilot.grasp_now() - pilot.bias - pilot.trim
                q_h = np.asarray(pilot._wrist()[1], float)
                for _ in range(max(1, int(hold_s / env.control_dt))):
                    a = pilot.action(p_h, q_h, 0.0)
                    a[7:] = torch.as_tensor(np.asarray(last, np.float32)[7:])
                    yield a
                return res
        try:
            act = next(gen)
        except StopIteration as e:
            pilot._c03_lag_allow = 0.0
            res = e.value
            if isinstance(res, dict):
                res["lag_max_mm"] = round(worst * 1e3, 1)
            return res
        last = act
        yield act


# ── the wrist's turns ────────────────────────────────────────────────────────────────────────────────────────────


def turn_safe(q0, q1, s):
    """_doors.turn_toward(q0, q1, s), except where its turn axis comes out of exactly zero length: no turn there, q1.
    turn_toward reads the turn from R1 R0^T and divides its antisymmetric part by 2 sin(angle).  When both quaternions
    are the same array of norm just under 1 (the hand's forward kinematics are float32: 1 - 5.2e-8), R1 R0^T is exactly
    symmetric with its trace just under 3, the angle comes out over 1e-6 rad (9.1e-4) with an axis of exactly zero
    length, and the 0/0 makes the pose NaN: from reset on seed 20, in a pick's descent at 183.05 s, the hand went 73 mm
    off its path in one step.  The test repeats turn_toward's own steps up to its axis, so every other call returns
    turn_toward's own numbers.  The fast moves (fast_to, go), the pacer and the front half's legs (_leg) turn through
    it; ring64's first leg (the measured wrist to a computed target) calls turn_toward itself."""
    R0, R1 = quat_to_mat(q0), quat_to_mat(q1)
    Rr = R1 @ R0.T
    ang = math.acos(max(-1.0, min(1.0, (float(np.trace(Rr)) - 1.0) / 2.0)))
    if (ang >= 1e-9 and math.sin(ang) > 1e-6 and Rr[2, 1] - Rr[1, 2] == 0.0 and Rr[0, 2] - Rr[2, 0] == 0.0
        and Rr[1, 0] - Rr[0, 1] == 0.0):
        return np.asarray(q1, float)
    return turn_toward(q0, q1, s)


# ── the front half: the ring off its hook, the keychain laid, key 1 freed, pinched and held ──────────────────────


F_STOP = 15.0       # N, the hand force that stops a move toward the parts (fread)


def fread(pilot):
    """The hand's force for the stops on moves toward the parts: the larger of the end-of-step reading and the
    largest 10 ms mean inside the control step just done (wrist_in_step, what guard61 and capped read)."""
    return max(hf(pilot), float(wrist_in_step(pilot.env)))


def fstep(pilot, gen, f_stop, where, rec=None):
    """A move toward the parts: gen's actions passed on, stopped after the first control step whose hand force
    (fread) reaches f_stop.  Returns None when gen ran to its end, else the stop's record (also appended to
    rec["fstops"])."""
    for a in gen:
        yield a
        f = fread(pilot)
        if f >= f_stop:
            gen.close()
            st = {"where": where, "t": _t(pilot.env), "f": round(f, 2), "lim": f_stop,
                  "cmd_mm": (np.asarray(pilot.last_p, float) * 1e3).round(1).tolist(),
                  "at_mm": (pilot.grasp_now() * 1e3).round(1).tolist()}
            if rec is not None:
                rec.setdefault("fstops", []).append(st)
            return st
    return None


def relieve(pilot, q, gap_fn, dz=0.003, t=0.25):
    """After a stop: the grasp point commanded dz above where it is measured (not where it was commanded) and
    held there t s, the fingers at gap_fn() (a squeeze kept): the push into the parts let go at once.  Returns the
    commanded point."""
    p = pilot.grasp_now() + UP * dz - np.asarray(pilot.bias, float) - np.asarray(pilot.trim, float)
    for _k in range(max(1, int(round(t / pilot.env.control_dt)))):
        yield pilot.action(p, q, gap_fn())
    return p


def guarded63(pilot, p0, p1, q, gap, speed, f_max, stop_fn=None):
    """guarded (the grasp point p0 -> p1 at speed, the fingers at gap; stopped where the hand or a finger
    bears more than f_max) with the hand's force read inside the step (fread), and stop_fn() (a reason, or None)
    checked after every step too.  Returns (reached, where it stopped, why)."""
    dt = pilot.env.control_dt
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / speed / dt)))
    for k in range(n):
        p = p0 + (p1 - p0) * (k + 1) / n
        yield pilot.action(p, q, gap)
        f = max(fread(pilot), max(_finger_forces(pilot)))
        if f > f_max:
            return False, p, f"force {f:.1f} N"
        if stop_fn is not None:
            w = stop_fn()
            if w:
                return False, p, w
    return True, p1, None


def lower63(env, pilot, p0, p1, q, gap_fn, v, f_stop, prm, where):
    """A held part (and the chain under it) lowered p0 -> p1 at v (m/s), slowed to low_v (0.01 m/s) while any part's
    lowest point is under low_h (15 mm) over the table, stopped after the first step whose hand force (fread) passes
    f_stop.  Returns the stopping force (N) or None; pilot.last_p is where it ended."""
    dt = env.control_dt
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 1e-6:
        return None
    u = (p1 - p0) / L
    s, k = 0.0, 0
    while s < L - 1e-9 and k < 4000:
        low = min(float(verts(pp)[:, 2].min()) for pp in parts(env).values()) - TABLE_Z
        vv = v if low > prm.get("low_h", 0.015) else min(v, prm.get("low_v", 0.01))
        s = min(L, s + vv * dt)
        k += 1
        yield pilot.action(p0 + u * s, q, gap_fn())
        f = fread(pilot)
        if f > f_stop:
            return round(f, 2)
    return None


def scene_pts(env):
    """Every part's points now (for scene_moved_mm)."""
    return {t: verts(p).copy() for t, p in parts(env).items()}


def scene_moved_mm(env, ref):
    """The farthest any point of any part has moved since ref (scene_pts), mm."""
    return max(float(np.linalg.norm(verts(p) - ref[t], axis=1).max()) for t, p in parts(env).items()
               if t in ref) * 1e3


def plan_fail(res):
    """A recovery that failed before it moved anything: it found no IK or no free option."""
    f = (res or {}).get("fail") or ""
    return f.startswith("no ") or f == "key 1 not free at any station"


def safe_close(pilot, p, q, gap_from, squeeze, speed=0.03, hold=0.15, f_abort=8.0):
    """close_on_key (close at speed until both fingers bear 0.5 N, then squeeze per finger and hold, the arm
    yielding), stopped when one finger or the hand bears more than f_abort before both touch (one finger on
    something the other does not reach: the drive would otherwise close with its full force).  Returns whether both
    fingers touched."""
    dt = pilot.env.control_dt
    n = max(1, int(gap_from / speed / dt))
    g, held = gap_from, None
    for k in range(n + max(1, int(hold / dt))):
        if held is None:
            ff = _finger_forces(pilot)
            if min(ff) > 0.5:
                held = g = pilot.squeeze_gap(squeeze, pilot.gap_now())
            elif max(ff) > f_abort or hf(pilot) > f_abort:
                pilot.grip_gap = gap_from
                for _ in range(max(1, int(0.3 / dt))):
                    yield pilot.action(p, q, gap_from)
                return False
            else:
                g = max(0.0, gap_from - speed * dt * (k + 1))
        yield pilot.action(p, q, g)
        pilot.give(np.eye(3))
    pilot.grip_gap = g
    return held is not None


def band_angle(env, tok):
    """The angle (deg) about the ring's axis of a part's ring hole centre, in the ring's frame (x, y in its plane)."""
    rp, rR = (np1(x) for x in env.ring_pose())
    rR = rR.reshape(3, 3)
    p = parts(env)[tok]
    kp, R = np1(p.entity.get_pos()), quat_to_mat(np1(p.entity.get_quat()))
    x0, x1, y0, y1 = KEY_HOLE[KEY_ASSETS[tok]]
    h = kp + R @ np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0])
    hl = rR.T @ (h - rp)
    return round(math.degrees(math.atan2(hl[1], hl[0])), 1)


def pile_report(env):
    """Each part: centre (mm), its x axis's yaw (deg), z_up, lowest and highest points over the table (mm), its
    hole's angle on the band (deg, ring frame); the ring's normal's z; which parts lie above which (vertex overlap)."""
    out = {}
    rp, rR = (np1(x) for x in env.ring_pose())
    rR = rR.reshape(3, 3)
    for tok, p in parts(env).items():
        V = verts(p)
        R = quat_to_mat(np1(p.entity.get_quat()))
        d = {"c": (V.mean(0)[:2] * 1e3).round(1).tolist(), "yaw": round(math.degrees(math.atan2(R[1, 0], R[0, 0]))),
             "zup": round(float(R[2, 2]), 2), "lo": round((float(V[:, 2].min()) - TABLE_Z) * 1e3, 1),
             "hi": round((float(V[:, 2].max()) - TABLE_Z) * 1e3, 1)}
        if tok != "ring":
            d["band"] = band_angle(env, tok)
        out[tok] = d
    out["ring"]["nz"] = round(float(rR[2, 2]), 2)
    return out


def part_frame(env, tok):
    """(origin, rotation) of a part (world)."""
    p = parts(env)[tok]
    return np1(p.entity.get_pos()), quat_to_mat(np1(p.entity.get_quat()))


def pick_part(env, pilot, extra, prm, tok=None):
    """pick14 for the part tok (prm "tok"): its far-end pinches (plan_pick_part, stations measured from its centre
    towards the end away from the ring), the free option with the longest edge contact, both its hover and pinch
    inside the joint limits; guarded descent, re-aim 12 mm above it, pinch.  The held part's pose in the hand goes
    to extra["held_tok"], extra["held_rel"] (its origin in the grasp-point frame)."""
    tok = tok or prm["tok"]
    dt = env.control_dt
    if "q7_ref" not in extra:
        ref_wrist(env, pilot, extra)
    p_s, q_s = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
    for _k in range(int(prm.get("t_rest", 2.0) / dt)):
        if max(float(np.linalg.norm(np1(pp.entity.get_dofs_velocity())[:3])) for pp in parts(env).values()) < 0.003:
            break
        yield pilot.action(p_s, q_s, prm.get("open_to", 0.03))
    yaws = prm.get("e_yaws", (0.0, 10.0, -10.0, 20.0, -20.0))
    f_guard = prm.get("f_guard", 3.0)
    grip_min = prm.get("e_grip_min", 0.004)
    rec = {"tok": tok, "tries": []}
    tried = set()

    def plans_now(sts=None, yw=None):
        a, cen, half_len = part_axis(env, tok)
        st = sts or [round(half_len - x, 4) for x in np.arange(prm.get("e_from_end", 0.006), half_len * 0.75, 0.002)]
        return plan_pick_part(env, tok, dense(env, skip=(tok,)), st, yw or yaws, dz=prm.get("e_dz", 0.0005))

    for _attempt in range(prm.get("pick_tries", 2)):
        pile_top = max(float(verts(p)[:, 2].max()) for p in parts(env).values())
        plans = plans_now()
        cands = sorted([b for b in plans if b[0][0] == 0 and -b[0][1] >= grip_min], key=lambda b: (b[0][1], -b[2]))
        opts = []
        for (score, (c, u, _v, half), xp, yaw) in cands[:prm.get("n_cands", 10)]:
            for sk in (1.0, -1.0):
                if (xp, yaw, sk) in tried:
                    continue
                q = pilot.quat_for(-UP, sk * u)
                gp = c + UP * pilot.tip_reach
                hover = np.array([gp[0], gp[1], pile_top + pilot.tip_reach + prm.get("safe", 0.04)])
                s_h = ik_near(env, pilot, hover, q, list(SEED_DOWN.values()))
                s_g = ik_near(env, pilot, gp, q, list(SEED_DOWN.values()))
                if s_h and s_g:
                    q7 = float(s_g[0][6])
                    room = min(q7 + 2.897, 2.897 - q7)
                    opts.append((room < prm.get("q7_margin", 0.25), score[1], -room, xp, yaw, sk, q, c, u, half,
                                 hover, s_h[0]))
        if not opts:
            rec["tries"].append({"n_opts": 0, "n_free": len(cands),
                                 "best": [(b[2], b[3], b[0][0], round(-b[0][1] * 1e3, 1)) for b in
                                          sorted(plans, key=lambda b: b[0])[:6]]})
            return rec
        opts.sort(key=lambda o: (o[0], o[1], o[2]))
        _, sc1, _, xp, yaw, sk, q, c, u, half, hover, q_hover = opts[0]
        tried.add((xp, yaw, sk))
        g_open = 2.0 * (half + OPEN_CLEAR)
        gp = c + UP * pilot.tip_reach
        start, q_s = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
        up = np.array([start[0], start[1], max(start[2], hover[2])])
        yield from go(pilot, start, up, q_s, q_s, 0.6, gap=g_open)
        yield from jtrap17(env, pilot, q_hover, gap=g_open)
        yield from pilot.reach(hover, q, g_open, timeout=0.8)
        t = {"xp": xp, "yaw": yaw, "sk": sk, "half_mm": round(half * 1e3, 2), "grip_mm": round(-sc1 * 1e3, 1)}
        clear = np.array([gp[0], gp[1], max(gp[2] + 0.012, pile_top + pilot.tip_reach + prm.get("pile_clear", 0.008))])
        ok, at = yield from guarded(pilot, hover, clear, q, g_open, prm.get("v_fast", 0.03), f_guard)
        if ok and clear[2] > gp[2] + 0.012:
            ok, at = yield from guarded(pilot, clear, gp + UP * 0.012, q, g_open, prm.get("v_slow", 0.008), f_guard)
        t["fast_ok"] = ok
        if ok:
            again = {(b[2], b[3]): b for b in plans_now((xp,), (yaw,))}
            if (xp, yaw) in again:
                (s2, (c2, u2, v2, half2), _, _) = again[(xp, yaw)]
                t.update({"re_hits": s2[0], "shift_mm": round(float(np.linalg.norm(c2 - c)) * 1e3, 2)})
                if s2[0] == 0 and np.linalg.norm(c2 - c) < prm.get("reaim_max", 0.008):
                    c, half = c2, half2
                    q = pilot.quat_for(-UP, sk * u2 if float(u2 @ u) >= 0 else -sk * u2)
                    gp = c + UP * pilot.tip_reach
                    g_open = 2.0 * (half + OPEN_CLEAR)
                    st = yield from fstep(pilot, go(pilot, at, gp + UP * 0.012, pilot.last_q, q, 0.5, gap=g_open),
                                          F_STOP, "re-aim", t)      # the re-aim stopped at F_STOP
                    if st is not None:
                        ok, at = False, np.asarray(pilot.last_p)
                    else:
                        ok, at = yield from guarded(pilot, gp + UP * 0.012, gp, q, g_open, prm.get("v_slow", 0.008),
                                                    f_guard)
                else:
                    ok = False
            else:
                ok = False
        t.update({"ok": ok, "hf": round(hf(pilot), 2)})
        rec["tries"].append(t)
        if not ok:
            up = np.asarray(pilot.last_p) + UP * 0.02
            yield from go(pilot, pilot.last_p, up, pilot.last_q, pilot.last_q, 0.8, gap=g_open)
            continue
        touched = yield from safe_close(pilot, gp, q, g_open, prm.get("e_squeeze", 3.0), hold=0.15)
        pilot.bias = np.zeros(3)
        fl = _finger_forces(pilot) if touched else [0.0, 0.0]
        rec.update({"xp": xp, "yaw": yaw, "sk": sk, "grip_ff": [round(x, 2) for x in fl],
                    "gap_mm": round(pilot.gap_now() * 1e3, 2)})
        rec["held"] = bool(min(fl) > 0.5)
        if rec["held"]:
            kp, R = part_frame(env, tok)
            Rw = quat_to_mat(pilot._wrist()[1])
            extra.update({"held_tok": tok, "held_rel": Rw.T @ (kp - pilot.grasp_now()), "held_R": Rw.T @ R,
                          "held_g_open": g_open, "held_q": q})
            return rec
        p_now = np.asarray(pilot.last_p)
        yield from go(pilot, p_now, p_now, pilot.last_q, pilot.last_q, 0.3, gap=g_open)
        yield from go(pilot, p_now, p_now + UP * 0.02, pilot.last_q, pilot.last_q, 0.8, gap=g_open)
    return rec


def held_grip(env, pilot, tok):
    """The contact force between part tok and each finger (left, right; N)."""
    names = _gnames(env)
    ids = {i for i, n in names.items() if n == tok}
    lf = {i for i, n in names.items() if n.startswith("hand:") and "left" in n}
    rf = {i for i, n in names.items() if n.startswith("hand:") and "right" in n}
    c = env.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
    ga, gb = np1(c["geom_a"]).ravel().astype(int), np1(c["geom_b"]).ravel().astype(int)
    f = np.linalg.norm(np1(c["force"]).reshape(-1, 3), axis=1)
    out = [0.0, 0.0]
    for i in range(len(ga)):
        a, b = int(ga[i]), int(gb[i])
        other = b if a in ids else (a if b in ids else None)
        if other is not None:
            if other in lf:
                out[0] += float(f[i])
            elif other in rf:
                out[1] += float(f[i])
    return out


def _sd_on(prm, site):
    """The drop fix on at this site (hang_e, grip_test, hold_s): drop_fix (default on) and site in sd_sites
    (default all three; a subset for tests)."""
    return bool(prm.get("drop_fix", True)) and site in prm.get("sd_sites", ("hang_e", "grip_test", "hold_s"))


def hold_weak(g, g_ref, prm):
    """The carried part's hold has weakened: the weaker finger's contact force (N) under max(sd_abs, sd_rel x the
    weaker finger's force when the lift began)."""
    return min(g) < max(prm.get("sd_abs", 1.0), prm.get("sd_rel", 0.15) * min(g_ref))      # 0.15 (0.3)


def set_down(env, pilot, p_now, q, p_floor, F, g_now, prm, why="", g_ref=None):
    """The hold on the carried part weakened at p_now: unless both fingers already bear nothing (the part is
    gone: the fingers open where they are), the squeeze raised to max(F, sd_n), the hand lowered at sd_v to p_floor
    (just above where the part was picked), stopping where the hand bears put_f; there the fingers open over 0.3 s
    and the hand rises 30 mm.  Returns a record."""
    dt = env.control_dt
    p_now, p_floor = np.asarray(p_now, float), np.asarray(p_floor, float)
    gone = max(g_now) < prm.get("sd_gone", 0.05)
    rec = {"why": why, "t": round(float(np1(env._ep_steps)[0]) * env.SIM_DT, 2), "grip": [round(x, 2) for x in g_now],
           "above_mm": round(float((p_now - p_floor) @ UP) * 1e3, 1), "gone": bool(gone)}
    if g_ref is not None:      # the hold's start reading
        rec["g_ref"] = [round(x, 2) for x in g_ref]
    at = p_now
    if not gone:
        Fs = max(F, prm.get("sd_n", 10.0))
        tgt = np.array([p_now[0], p_now[1], min(float(p_now[2]), float(p_floor[2]))])
        stop = yield from lower63(env, pilot, p_now, tgt, q, lambda: servo_gap(pilot, Fs), prm.get("sd_v", 0.10),
                                  prm.get("put_f", 3.0), prm, "set_down")
        at = np.asarray(pilot.last_p, float)
        rec["hf_stop"] = stop
    g1 = float(pilot.gap_now())
    g_open = max(0.012, g1 + 0.006)
    m = int(0.3 / dt)
    for k in range(m):
        yield pilot.action(at, q, g1 + (g_open - g1) * smooth((k + 1) / m))
    up = at + UP * 0.03
    n2 = max(2, int(0.03 / 0.04 / dt))
    for k in range(n2):
        yield pilot.action(at + (up - at) * smooth((k + 1) / n2), q, g_open)
    rec["down_mm"] = round(float(at[2]) * 1e3, 1)
    return rec


def row_now(env):
    """The parts hanging from the ring's bottom, ordered along the band's tangent there (the ring's horizontal in-plane
    direction): (order, tangent, positions mm).  Excludes the held part."""
    rp, rR = (np1(x) for x in env.ring_pose())
    rR = rR.reshape(3, 3)
    n = rR[:, 2]
    t = np.cross(n, UP)
    t = t / max(np.linalg.norm(t), 1e-9)
    pos = {}
    for tok, p in env.keychain.items():
        pos[tok] = float((np1(p.entity.get_pos()) - rp) @ t)
    order = sorted(pos, key=pos.get)
    return order, t, {k: round(v * 1e3, 1) for k, v in pos.items()}


def _others_still(env, skip=()):
    return max(float(np.linalg.norm(np1(pp.entity.get_dofs_velocity())[:3])) for t, pp in parts(env).items()
               if t not in skip)


def back_open(pilot, p_from, p_to, q, g_open, t_back=0.8, t_open=0.3):
    """Away from a failed pinch with the fingers' gap held (p_from -> p_to over t_back s, the wrist at q), then
    the fingers opened to g_open there (over t_open s): they open only once clear of the parts (opened at once
    while backing off, the lower finger of a turned hand was driven into what lies under it)."""
    g_now = float(pilot.gap_now())
    yield from go(pilot, p_from, p_to, q, q, t_back, gap=g_now)
    m = max(2, int(t_open / pilot.env.control_dt))
    p_to = np.asarray(p_to, float)
    for k in range(m):
        yield pilot.action(p_to, q, g_now + (g_open - g_now) * smooth((k + 1) / m))


def on_ring(env):
    """The keys and the fob on the ring now (the env's own pick_place.linking_number: +-1 on the ring, 0 off it)."""
    rp, rR = env.ring_pose()
    out = []
    for tok, p in parts(env).items():
        if tok in KEY_ASSETS:
            e = p.entity
            n = linking_number(rp, rR, e.get_pos().reshape(1, 3), _quat_mat(e.get_quat().reshape(1, 4)),
                               KEY_ASSETS[tok])
            if int(np.asarray(n.cpu()).reshape(-1)[0]) != 0:
                out.append(tok)
    return out


def _fixed_boxes(env):
    """The door's and the board's geoms' world boxes ([lo, hi]) with their tops under 80 mm over the table: what
    a chain hanging low could rest on besides the table and the parts (the door frame's front rail: about 13 mm)."""
    out = []
    for ent in (getattr(env, "door", None), getattr(env, "board", None)):
        e = getattr(ent, "entity", None)
        if e is None:
            continue
        for g in e.geoms:
            bb = np1(g.get_AABB()).reshape(-1, 2, 3)[0]
            if bb[1, 2] < TABLE_Z + 0.08:
                out.append(bb)
    return out


def chain_low(env, tok, boxes=(), shift=None, pad=0.005, tol=0.002):
    """The clearance (m) of what hangs from the hand (the held part tok, the ring and the parts on the ring now,
    on_ring; tok alone when it is a key off the ring) over what lies under it: per vertex (moved by shift in x, y: a
    carry), its height over the highest of the table, the parts off the ring (their vertices within pad in x and y,
    at most tol over it) and the boxes (_fixed_boxes, the same test); the least over the vertices.  A part lying
    apart under the chain would otherwise carry it."""
    P = parts(env)
    linked = on_ring(env)
    hang = {tok, "ring", *linked} if (tok == "ring" or tok in linked) else {tok}
    H = np.concatenate([verts(P[t]) for t in hang if t in P])
    if shift is not None:
        H = H + np.array([shift[0], shift[1], 0.0])
    floor = np.full(len(H), float(TABLE_Z))
    cell = {}
    for t, p in P.items():
        if t in hang:
            continue
        V = verts(p)
        for (i, j), z in zip(map(tuple, np.floor(V[:, :2] / pad).astype(np.int64)), V[:, 2], strict=False):
            if z > cell.get((i, j), -1.0):
                cell[(i, j)] = float(z)
    if cell:
        for k, (i, j) in enumerate(map(tuple, np.floor(H[:, :2] / pad).astype(np.int64))):
            zt = max(cell.get((i + a, j + b), -1.0) for a in (-1, 0, 1) for b in (-1, 0, 1))
            if TABLE_Z < zt <= H[k, 2] + tol:
                floor[k] = max(floor[k], zt)
    for lo, hi in boxes:
        m = ((H[:, 0] > lo[0] - pad) & (H[:, 0] < hi[0] + pad) & (H[:, 1] > lo[1] - pad) & (H[:, 1] < hi[1] + pad)
             & (hi[2] <= H[:, 2] + tol))
        floor[m] = np.maximum(floor[m], hi[2])
    return float((H[:, 2] - floor).min())


def lift_clear(env, pilot, tok, p0, q, z0, h, F, g_ref, prm, rec, why, site="hang_e", grip_fn=None, sd_gen=None):
    """The held part tok lifted straight up from z0 (m over p0, where it was pinched) at v_hang (speed ramps of
    t_hang_ramp, 0.15 s) until what hangs from the hand clears what lies under it by hang_clear (chain_low; the stop's
    ramp counted), at most to h over p0; the set-down rule watches the hold every step as at the site's own lift (site:
    hang_e or hold_s; grip_fn: its reading of the hold, default held_grip; sd_gen(g): its set-down, default hang_e's
    set_down).  Returns (the height over p0 reached, the set-down's record or None); rec gets low_g (the weakest hold
    seen) and lo_mm (the clearance read when the stop began)."""
    dt = env.control_dt
    v = prm.get("v_hang", 0.04)
    clear = prm.get("hang_clear", 0.010)
    a_r = v / max(prm.get("t_hang_ramp", 0.15), dt)
    boxes = _fixed_boxes(env)
    z, vz, stopping = float(z0), 0.0, False
    low_g = rec.get("low_g", 9.0)
    while True:
        if not stopping:
            lo = chain_low(env, tok, boxes)
            d_stop = vz * vz / (2.0 * a_r)
            if lo + d_stop >= clear or z + d_stop >= h - 1e-4:
                stopping = True
                rec["lo_mm"] = round(lo * 1e3, 1)
        vz = max(0.0, vz - a_r * dt) if stopping else min(v, vz + a_r * dt)
        if stopping and vz <= 0.0:
            rec["low_g"] = low_g
            return z, None
        z = min(h, z + vz * dt)
        p_k = p0 + UP * z
        yield pilot.action(p_k, q, servo_gap(pilot, F))
        g = held_grip(env, pilot, tok) if grip_fn is None else grip_fn()
        low_g = min(low_g, min(g))
        if _sd_on(prm, site) and hold_weak(g, g_ref, prm):
            rec["low_g"] = low_g
            if sd_gen is None:
                sd = yield from set_down(env, pilot, p_k, q, p0 + UP * 0.002, F, g, prm, why=why, g_ref=g_ref)
            else:
                sd = yield from sd_gen(g)
            return z, sd


def carry_rise(env, pilot, tok, p_now, over, q, F, prm, rec, extra):
    """The low hang: before a carry at the hang's height, what hangs from the hand checked along the carry (n_carry_chk
    positions, moved with the hand: chain_low) against what lies on the table and the door's and the board's low geoms;
    where it would pass under hang_clear over them, the hand first rises straight up (smoothstep, at most v_hang at its
    peak) by the shortfall, at most to hang_cap_z.  Returns the carry's start and end, raised alike."""
    clear = prm.get("hang_clear", 0.010)
    if not clear:
        return p_now, over
    boxes = _fixed_boxes(env)
    d = (np.asarray(over, float) - np.asarray(p_now, float))[:2]
    worst = min(chain_low(env, tok, boxes, shift=d * f) for f in np.linspace(0.0, 1.0, prm.get("n_carry_chk", 9)))
    rise = max(0.0, clear - worst)
    cap = extra.get("hang_cap_z")
    if cap is not None:
        rise = min(rise, max(0.0, float(cap) - float(p_now[2])))
    rec["carry_clear_mm"] = round(worst * 1e3, 1)
    if rise > 0.0005:
        rec["carry_rise_mm"] = round(rise * 1e3, 1)
        dt = env.control_dt
        n = max(2, int(1.5 * rise / prm.get("v_hang", 0.04) / dt))
        for k in range(n):
            yield pilot.action(p_now + UP * rise * smooth((k + 1) / n), q, servo_gap(pilot, F))
        p_now, over = p_now + UP * rise, over + UP * rise
    return p_now, over


def hang_e(env, pilot, extra, prm):
    """The held part (pick_part) squeezed e_carry_n, lifted h_hang straight up and held still until the rest of the
    keychain hangs at rest under it (or t_hang): the ring from its hole, the others in a row at the ring's bottom.
    With hang_clear on (the low hang): lifted only until what hangs from the hand clears what lies under it by
    hang_clear (10 mm; lift_clear), at most h_hang; after an untilt lifted again the same way if the turn lowered the
    chain; the set-down rule and the still hang (the row read at rest) as without it.  hang_clear 0: lifted the whole
    h_hang."""
    tok = extra.get("held_tok")
    if tok is None:
        return {"skipped": True}
    dt = env.control_dt
    F0, F = prm.get("e_squeeze", 3.0), prm.get("e_carry_n", 6.0)
    p0, q0 = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    n = int(0.3 / dt)
    for k in range(n):
        yield pilot.action(p0, q0, servo_gap(pilot, F0 + (F - F0) * smooth((k + 1) / n)))
    h = prm.get("h_hang", 0.12)
    n = max(2, int(h / prm.get("v_hang", 0.04) / dt))
    low_g = 9.0
    g_ref = held_grip(env, pilot, tok)          # the hold when the lift begins
    if tok == "key1":       # its pinch record; the re-pinch when k1_route allows one (_rp_left)
        pc = log_pinch(env, "ramp", None, g_ref, F)
        if extra.get("_rp_left", 0) > 0 and min(g_ref) < prm.get("rp_fmin", 1.0):
            return {"tok": tok, "weak": True, "held": False, "g_ref": [round(x, 2) for x in g_ref],
                    "contacts": pc["contacts"]}
    clear = prm.get("hang_clear", 0.010)
    lc = {}
    extra["hang_cap_z"] = float(p0[2] + h)
    if clear:       # the low hang
        z, sd = yield from lift_clear(env, pilot, tok, p0, q0, 0.0, h, F, g_ref, prm, lc, "hang_e lift")
        low_g = min(low_g, lc.get("low_g", 9.0))
        if sd is not None:
            return {"tok": tok, "grip_min_lift": round(low_g, 2), "held": False, "set_down": sd,
                    "fail": "hold weakened: set down", "h_lift_mm": round(z * 1e3, 1)}
    else:
        for k in range(n):
            p_k = p0 + UP * h * smooth((k + 1) / n)
            yield pilot.action(p_k, q0, servo_gap(pilot, F))
            g = held_grip(env, pilot, tok)
            low_g = min(low_g, min(g))
            if _sd_on(prm, "hang_e") and hold_weak(g, g_ref, prm):
                sd = yield from set_down(env, pilot, p_k, q0, p0 + UP * 0.002, F, g, prm, why="hang_e lift",
                                         g_ref=g_ref)
                return {"tok": tok, "grip_min_lift": round(low_g, 2), "held": False, "set_down": sd,
                        "fail": "hold weakened: set down"}
        z = h
    p_up = p0 + UP * z
    if extra.get("untilt_q") is not None:
        # a pinch made with the hand turned to the part's face: back to fingers down, clear of the pile
        q_dn = np.asarray(extra.pop("untilt_q"), float)
        deg = float(extra.pop("untilt_deg", 20.0))
        for a in go(pilot, p_up, p_up, q0, q_dn, max(0.5, deg / prm.get("w_untilt", 40.0)), F=F):
            yield a
            g = held_grip(env, pilot, tok)
            if _sd_on(prm, "hang_e") and hold_weak(g, g_ref, prm):     # the untilt watched too
                sd = yield from set_down(env, pilot, p_up, np.asarray(pilot.last_q, float), p0 + UP * 0.002, F, g,
                                         prm, why="hang_e untilt", g_ref=g_ref)
                return {"tok": tok, "grip_min_lift": round(low_g, 2), "held": False, "set_down": sd,
                        "fail": "hold weakened: set down"}
        q0 = q_dn
        extra["held_q"] = q_dn
        if clear:       # the turn can lower the chain (the held part turns about the pinch): lifted again
            z1 = z
            z, sd = yield from lift_clear(env, pilot, tok, p0, q0, z, h, F, g_ref, prm, lc, "hang_e relift")
            low_g = min(low_g, lc.get("low_g", 9.0))
            lc["relift_mm"] = round((z - z1) * 1e3, 1)
            if sd is not None:
                return {"tok": tok, "grip_min_lift": round(low_g, 2), "held": False, "set_down": sd,
                        "fail": "hold weakened: set down", "h_lift_mm": round(z * 1e3, 1)}
            p_up = p0 + UP * z
    k_end = 0
    for k in range(int(prm.get("t_hang", 2.5) / dt)):
        yield pilot.action(p_up, q0, servo_gap(pilot, F))
        k_end = k
        g = held_grip(env, pilot, tok)
        if _sd_on(prm, "hang_e") and hold_weak(g, g_ref, prm):
            sd = yield from set_down(env, pilot, p_up, q0, p0 + UP * 0.002, F, g, prm, why="hang_e hang", g_ref=g_ref)
            return {"tok": tok, "grip_min_lift": round(low_g, 2), "held": False, "set_down": sd,
                    "fail": "hold weakened: set down"}
        if k * dt >= prm.get("t_hang_min", 0.8) and _others_still(env, (tok,)) < prm.get("v_still", 0.01):
            break
    order, t, pos = row_now(env)
    order = [o for o in order if o != tok]
    g = held_grip(env, pilot, tok)
    rec = {"tok": tok, "order": order, "pos_mm": {k: v for k, v in pos.items() if k != tok},
           "t_wait": round((k_end + 1) * dt, 2), "v_left": round(_others_still(env, (tok,)), 4),
           "grip": [round(x, 2) for x in g], "grip_min_lift": round(low_g, 2),
           "lowest_mm": round(min(float(verts(p)[:, 2].min()) for p in parts(env).values()) * 1e3 - TABLE_Z * 1e3, 1),
           "held": bool(min(g) > 0.2), "g_ref": [round(x, 2) for x in g_ref]}
    if clear:       # the low hang's record
        rec.update({"h_lift_mm": round(z * 1e3, 1), "capped": bool(z >= h - 1e-3), "lo_mm": lc.get("lo_mm"),
                    "clear_mm": round(chain_low(env, tok, _fixed_boxes(env)) * 1e3, 1)})
        if "relift_mm" in lc:
            rec["relift_mm"] = lc["relift_mm"]
    extra["hang_p"], extra["hang_q"] = p_up, q0
    if not rec["held"]:
        rec["fail"] = "held part lost"
    return rec


def _lay_times(prm, L, dz):
    """The drag's duration with the caps on the speeds where the hanging parts meet the table: lay_vdn on the
    downward speed, lay_vmax on the speed (m/s, peak of the smoothstep: 1.5 x the mean; None: no cap)."""
    t = prm.get("t_drag", 2.5)
    if prm.get("lay_vdn"):
        t = max(t, 1.5 * dz / prm["lay_vdn"])
    if prm.get("lay_vmax"):
        t = max(t, 1.5 * math.hypot(L, dz) / prm["lay_vmax"])
    return t


def _lay_on_time(prm, on, drop):
    t = prm.get("t_lay", 1.5)
    if prm.get("lay_vdn"):
        t = max(t, 1.5 * drop / prm["lay_vdn"])
    if prm.get("lay_vmax"):
        t = max(t, 1.5 * math.hypot(on, drop) / prm["lay_vmax"])
    return t


def _stop_now(pilot, f_stop, where, rec):
    """The stop check after a step of a move toward the parts: the stop's record when fread reaches f_stop."""
    f = fread(pilot)
    if f < f_stop:
        return None
    st = {"where": where, "t": _t(pilot.env), "f": round(f, 2), "lim": f_stop,
          "cmd_mm": (np.asarray(pilot.last_p, float) * 1e3).round(1).tolist(),
          "at_mm": (pilot.grasp_now() * 1e3).round(1).tolist()}
    rec.setdefault("fstops", []).append(st)
    return st


def strut_near(env, pilot, tok, prm):
    """A part (not the held one) that stands on the table (its lowest point within strut_on, 1.5 mm, of it) and
    reaches up under the hand (its points within strut_r, 25 mm, of the grasp point across) to within strut_h (12 mm)
    of the held part's lowest point or of the fingertips: the hand coming down on it would push it into the table
    (a strut).  Returns {part: gap mm} for those parts ({} if none)."""
    g = pilot.grasp_now()
    tips = float(g[2]) - float(pilot.tip_reach)
    low_h = tips
    if tok is not None:
        low_h = min(low_h, float(verts(parts(env)[tok])[:, 2].min()))
    out = {}
    for t, pp in parts(env).items():
        if t == tok:
            continue
        V = verts(pp)
        if float(V[:, 2].min()) - TABLE_Z > prm.get("strut_on", 0.0015):
            continue
        m = np.linalg.norm(V[:, :2] - g[:2], axis=1) < prm.get("strut_r", 0.025)
        if not m.any():
            continue
        gap = low_h - float(V[m, 2].max())
        if gap < prm.get("strut_h", 0.012):
            out[t] = round(gap * 1e3, 1)
    return out


def seg63(env, pilot, p0, p1, q, gap_fn, T, f_stop, where, rec, tok=None, prm=None, slow_fn=None):
    """One smoothstep move p0 -> p1 over T s toward the parts (as the lays' loops), with (a) the stop: after the
    first control step whose hand force (fread) reaches f_stop it returns the stop's record; (b) the slow mode: while
    strut_near finds a part standing under the hand within reach of what it carries, the commanded point moves at
    most lay_vslow (m/s) per step, so the hand closes on such a part slowly enough for the stop to read it before the
    push grows; (c) with slow_fn (a callable giving a speed cap in m/s, or None) the step is capped at that speed
    while it gives one (lay_on_slow).  Returns None when p1 was reached.  rec["slow_steps"] counts the slowed
    steps."""
    prm = prm or {}
    dt = env.control_dt
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v_s = prm.get("lay_vslow", 0.003)
    tau, p_prev = 0.0, p0
    k = 0
    while tau < T - 1e-9 and k < 20000:
        k += 1
        tau_n = min(T, tau + dt)
        p_n = p0 + (p1 - p0) * smooth(tau_n / T)
        step = float(np.linalg.norm(p_n - p_prev))
        cap = None
        if step > v_s * dt and prm.get("strut_slow", True) and strut_near(env, pilot, tok, prm):
            cap = v_s
        if cap is None and slow_fn is not None:
            cap = slow_fn()
        if cap is not None and step > cap * dt:
            tau_n = tau + dt * (cap * dt / step)
            p_n = p0 + (p1 - p0) * smooth(min(1.0, tau_n / T))
            rec["slow_steps"] = rec.get("slow_steps", 0) + 1
        tau, p_prev = tau_n, p_n
        yield pilot.action(p_n, q, gap_fn())
        rec["peak_hf"] = max(rec.get("peak_hf", 0.0), hf(pilot))
        st = _stop_now(pilot, f_stop, where, rec)
        if st is not None:
            # what the stop left of the move
            st["left_mm"] = round(float(np.linalg.norm(p1 - p_n)) * 1e3, 1)
            return st
    return None


def hanging_low(env, tok, prm, where, rec):
    """The lowest point of the parts that hang under the held part tok: every part but tok whose lowest point is over
    hang_min (5 mm) above the table.  A part lying on the table does not hang from the hand and is left out: on seed 1
    the fob lay apart, off the ring since the chain fell 128 mm at 34.85 s, and a lay that took its height for the
    chain's went 2 mm up instead of about 90 mm down; its lay-on lowered the ring 118 mm, at up to 5.9 mm a control
    step, onto the three keys still hanging under it (66.1 N at the guard's first reading, 85.5 N in its response).
    Returns (that lowest z, or None when nothing hangs; {part: mm over the table} of the parts lying apart)."""
    lows = {tt: float(verts(p)[:, 2].min()) for tt, p in parts(env).items() if tt != tok}
    hang = {tt: v for tt, v in lows.items() if v - TABLE_Z > prm.get("hang_min", 0.005)}
    lying = {tt: round((v - TABLE_Z) * 1e3, 1) for tt, v in lows.items() if tt not in hang}
    if lying:
        rec["apart"] = lying
    return (min(hang.values()) if hang else None), lying


def lay_on_slow(env, pilot, tok, apart, prm, rec, where):
    """The backstop for a lay-on that starts with none of the chain on the table yet (every part but the held one and
    those lying apart more than lay_hang_h, 20 mm, above it: the descent and the drag did not bring the chain down).
    Then, while the chain's lowest point is within lay_hang_near (30 mm) plus the arm's lag (commanded less measured
    grasp point) of the table, the lay-on's commanded point moves at most lay_hang_v (0.01 m/s) a step, so the stop
    reads the first touch before the hand closes on what is under it.  Returns seg63's slow_fn, or None (the lay-on not
    slowed)."""
    chain = [tt for tt in parts(env) if tt != tok and tt not in apart]
    if not chain or not prm.get("lay_hang_slow", True):
        return None

    def h_low():
        return min(float(verts(parts(env)[tt])[:, 2].min()) for tt in chain) - TABLE_Z

    h0 = h_low()
    if h0 <= prm.get("lay_hang_h", 0.02):
        return None
    rec["lay_hang_mm"] = round(h0 * 1e3, 1)
    v = prm.get("lay_hang_v", 0.01)

    def fn():
        lag = float(np.linalg.norm(np.asarray(pilot.last_p, float) - pilot.grasp_now()))
        return v if h_low() < prm.get("lay_hang_near", 0.03) + lag else None
    return fn


def lay_e(env, pilot, extra, prm):
    """The keychain hanging from the held part laid down like dominoes along its row with key 1's end last (on top): the
    hand carried so that the ring's centre is over e_spot less drag_len along the drag (towards key 1's end of the row),
    lowered until the lowest part is 2 mm over the table, then on down drag_dz while moving drag_len along the drag;
    then on along it lay_on while the held part comes down to e_drop over the table; let go, rise and let the pile
    settle.
    Every move of the lay toward the table (the carry, the descent, the drag, the corner, the lay-on) stops after the
    first control step whose hand force (fread) reaches lay_fstop; then the hand is commanded relieve_dz over where it
    is measured (the push let go at once) and the held part is let go there (the rest of the lay skipped; a carry stop
    goes on with the lay from where it stopped).  The drag and the lay-on, where the hanging parts meet the table, are
    slowed to lay_vdn downwards and lay_vmax overall (_lay_times).  Without the stops a lay-on reached 85.5 N on seed
    1."""
    tok = extra.get("held_tok")
    if tok is None:
        return {"skipped": True}
    dt = env.control_dt
    F = prm.get("e_carry_n", 6.0)
    f_lay = prm.get("lay_fstop", 10.0)
    order, t, pos = row_now(env)
    order = [o for o in order if o != tok]
    rec = {"order": order}
    if "key1" not in (order[0], order[-1]):
        rec["warn"] = "key 1 not at an end of the row"
    sgn = 1.0 if pos["key1"] >= max(v for k, v in pos.items() if k != tok) else -1.0
    d = np.array([t[0], t[1], 0.0]) * sgn
    d = d / np.linalg.norm(d)
    if prm.get("e_drag_flip"):
        d = -d
    if prm.get("e_min_behind", True):
        # the drag pointing so that the fewest parts are behind key 1 (the back of the row lands last, on top):
        # with d along +t the parts at smaller t are behind it
        tk = pos["key1"]
        n_lo = sum(1 for k, v in pos.items() if k not in (tok, "key1") and v < tk)
        n_hi = sum(1 for k, v in pos.items() if k not in (tok, "key1") and v > tk)
        tt = unit(np.array([t[0], t[1], 0.0]))
        d = tt if n_lo <= n_hi else -tt
        rec["behind"] = min(n_lo, n_hi)
    L, dz = prm.get("drag_len", 0.04), prm.get("drag_dz", 0.02)
    spot = np.array([*prm.get("e_spot", (0.40, -0.34)), TABLE_Z])
    rp = np1(env.ring_pose()[0])
    gp = np.asarray(pilot.last_p, float)
    q = np.asarray(pilot.last_q, float)
    off = gp - rp
    off[2] = 0.0
    start_xy = spot - d * L + off
    p_now = gp.copy()
    over = np.array([start_xy[0], start_xy[1], p_now[2]])
    p_now, over = yield from carry_rise(env, pilot, tok, p_now, over, q, F, prm, rec, extra)

    def sq():
        return servo_gap(pilot, F)

    st = yield from fstep(pilot, fast_to(pilot, p_now, over, q, q, servo_gap(pilot, F), prm.get("t_carry", 1.8), dt),
                          f_lay, "lay_e carry", rec)
    if st is not None:      # the lay goes on from where the carry stopped
        over = yield from relieve(pilot, q, sq, prm.get("relieve_dz", 0.003))
        st = None
    for k in range(int(prm.get("t_damp", 1.2) / dt)):
        yield pilot.action(over, q, servo_gap(pilot, F))
        if k * dt > 0.3 and _others_still(env, (tok,)) < 0.01:
            break
    low, apart = hanging_low(env, tok, prm, "lay_e", rec)      # the hanging parts only
    down = over.copy()
    if low is not None:
        down[2] = over[2] - (low - TABLE_Z - 0.002)
    n = max(2, int(prm.get("t_down", 1.5) / dt))
    st = yield from seg63(env, pilot, over, down, q, sq, n * dt, f_lay, "lay_e down", rec, tok, prm)
    peak = 0.0
    n_d = int(_lay_times(prm, L, dz) / dt)
    corner = None
    p = down + d * L - UP * dz
    if st is None and not prm.get("e_corner"):
        st = yield from seg63(env, pilot, down, p, q, sq, n_d * dt, f_lay, "lay_e drag", rec, tok, prm)
    for k in range(n_d if (st is None and prm.get("e_corner")) else 0):
        f = smooth((k + 1) / n_d)
        p_k = down + d * L * f - UP * dz * f
        yield pilot.action(p_k, q, servo_gap(pilot, F))
        peak = max(peak, hf(pilot))
        st = _stop_now(pilot, f_lay, "lay_e drag", rec)
        if st is not None:
            break
        if prm.get("e_corner") and k >= n_d // 5:
            lows = {tt: float(verts(pp)[:, 2].min()) - TABLE_Z for tt, pp in env.keychain.items() if tt != tok}
            if lows["key1"] > prm.get("corner_k1_up", 0.004) and all(
                    v < prm.get("corner_down", 0.002) for tt, v in lows.items() if tt != "key1"):
                corner = {"k": k, "f": round(f, 2)}
                p = p_k
                break
    d_on = d
    if corner is not None and st is None:
        # the rest of the way turned square to the row, so key 1 (still hanging) trails across it: towards the side
        # the lying parts are on, so key 1 lands on the side away from them
        w = np.cross(UP, d)
        cen = np.mean([np1(pp.entity.get_pos()) for tt, pp in env.keychain.items() if tt not in (tok, "key1")], axis=0)
        sw = 1.0 if float((cen - np1(env.ring_pose()[0])) @ w) >= 0 else -1.0
        w = w * sw * (-1.0 if prm.get("corner_flip") else 1.0)
        Lc = prm.get("corner_len", 0.04)
        dzc = max(0.0, dz * (1.0 - corner["f"])) + prm.get("corner_dz", 0.0)
        n_c = max(2, int(max(prm.get("t_corner", 2.0), _lay_times(dict(prm, t_drag=0.0), Lc, dzc)) / dt))
        p_c = p.copy()
        for k in range(n_c):
            f = smooth((k + 1) / n_c)
            yield pilot.action(p_c + w * Lc * f - UP * dzc * f, q, servo_gap(pilot, F))
            peak = max(peak, hf(pilot))
            st = _stop_now(pilot, f_lay, "lay_e corner", rec)
            if st is not None:
                break
        p = p_c + w * Lc - UP * dzc
        d_on = w
        corner["w"] = w.round(3).tolist()
    if st is None:
        # the held part down along the drag, its lowest point e_drop over the table
        Vh = verts(parts(env)[tok])
        drop = max(0.0, float(Vh[:, 2].min()) - TABLE_Z - prm.get("e_drop", 0.002))
        on = prm.get("lay_on", 0.02)
        n = max(2, int(_lay_on_time(prm, on, drop) / dt))
        sl = lay_on_slow(env, pilot, tok, apart, prm, rec, "lay_e on")
        st = yield from seg63(env, pilot, p, p + d_on * on - UP * drop, q, sq, n * dt, f_lay, "lay_e on", rec, tok, prm,
                              slow_fn=sl)
        p = p + d_on * on - UP * drop
    if st is not None:      # the push let go at once; the held part let go there
        p = yield from relieve(pilot, q, sq, prm.get("relieve_dz", 0.003))
        rec["fstop"] = st["where"]
    g0 = servo_gap(pilot, F)
    g_open = extra.get("held_g_open", 0.02) + 0.004
    m = int(0.3 / dt)
    for k in range(m):
        yield pilot.action(p, q, g0 + (g_open - g0) * smooth((k + 1) / m))
    up_p = p + UP * 0.05
    yield from fast_to(pilot, p, up_p, q, q, g_open, 0.6, dt)
    for k in range(int(prm.get("t_settle", 1.0) / dt)):
        yield pilot.action(up_p, q, g_open)
        if k * dt > 0.4 and _others_still(env) < 0.003:
            break
    for kk in ("held_tok", "held_rel", "held_R", "held_g_open", "held_q"):
        extra.pop(kk, None)
    kp, R = key1_pose(env)
    rec.update({"dir": d.round(3).tolist(), "sgn": sgn, "hf_max": round(max(peak, rec.pop("peak_hf", 0.0)), 2),
                "z_up": round(float(R[2, 2]), 3), "corner": corner, "pile": pile_report(env),
                "t_drag": round(n_d * dt, 2)})
    return rec


def _hold_set_down(env, pilot, extra, prm, g, F, why, g_ref=None):
    """hold_s's set-down, key 1's hold weakened while lifted: put_down at sd_v with the squeeze raised to sd_n (or, when
    neither finger bears anything, the fingers opened where they are); the pinch keys dropped."""
    gone = max(g) < prm.get("sd_gone", 0.05)
    p_now = np.asarray(pilot.last_p, float)
    pp = extra.get("pick_p")
    rec = {"why": why, "t": round(float(np1(env._ep_steps)[0]) * env.SIM_DT, 2), "grip": [round(x, 2) for x in g],
           "above_mm": None if pp is None else round((float(p_now[2]) - float(np.asarray(pp)[2])) * 1e3, 1),
           "gone": bool(gone)}
    if g_ref is not None:
        rec["g_ref"] = [round(x, 2) for x in g_ref]
    if gone:
        r = yield from set_down(env, pilot, p_now, np.asarray(pilot.last_q, float), p_now, F, g, prm, why=why,
                                g_ref=g_ref)
        for kk in ("pick_p", "pick_q", "pick_F", "rel", "pick_xp", "pick_tilt", "pre_lift", "grip_F_now", "lifted",
                   "p_up", "q_up", "carry_n", "pinch_k", "pinch_gap"):
            extra.pop(kk, None)
        rec.update({"down_mm": r.get("down_mm")})
        return rec
    extra["carry_n"] = max(F, prm.get("sd_n", 10.0))
    r = yield from put_down(env, pilot, extra, dict(prm, put_v=prm.get("sd_v", 0.10)))
    rec.update(r)
    return rec


def hold_s(env, pilot, extra, prm):
    """The hold: key 1 (held by pick14 at its tip end) squeezed carry_n, lifted h_lift straight up (the leg checked
    first, check16) and held still t_hold; the lifted pose goes to extra (lifted, p_up, q_up).  With hold_clear (default
    hang_clear, 10 mm: the low hand-off) key 1 is lifted only until the chain hanging from it clears what lies under it
    by hold_clear (lift_clear at v_lift), at most h_lift (the leg to h_lift still checked first); the hold check (the
    set-down rule, the still hold, the strict pinch check) is the same either way.  Lifted the whole 110 mm on seed 1,
    key 1 slipped out of the hold at 108.0 s and the fall took all four parts off the ring."""
    if "rel" not in extra:
        return {"skipped": True}
    dt = env.control_dt
    F0, F = extra.pop("grip_F_now", extra.get("pick_F", 3.0)), prm.get("carry_n", 8.0)
    tip_clear, door_clear = prm.get("tip_clear", 0.0008), prm.get("door_clear", 0.002)
    p0, q0 = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    n = int(0.3 / dt)
    for k in range(n):
        yield pilot.action(p0, q0, servo_gap(pilot, F0 + (F - F0) * smooth((k + 1) / n)))
    L_h = local_pts(env, pilot)
    h_lift = prm.get("h_lift", 0.11) - extra.pop("pre_lift", 0.0)
    p_up = p0 + UP * h_lift
    leg = segment(p0, q0, p_up, q0, max(2, int(h_lift / prm.get("v_lift", 0.04) / dt)))
    c = check16(env, leg, L_h, tip_clear, door_clear)
    rec = {"check_lift": c}
    if not c["ok"]:
        rec["fail"] = "lift not clear"
        return rec
    # the hold watched through the lift and the hold; on weakening key 1 and the chain are set down where key 1
    # was pinched (put_down at sd_v, the squeeze raised) instead of carried on
    g_ref = key1_grip(env)
    rec["g_ref"] = [round(x, 2) for x in g_ref]
    clear = prm.get("hold_clear", prm.get("hang_clear", 0.010))
    if clear:       # the low hand-off
        lc = {}
        z, sd = yield from lift_clear(
            env, pilot, "key1", p0, q0, 0.0, h_lift, F, g_ref,
            dict(prm, hang_clear=clear, v_hang=prm.get("v_lift", 0.04)), lc, "hold_s lift", site="hold_s",
            grip_fn=lambda: key1_grip(env),
            sd_gen=lambda g: _hold_set_down(env, pilot, extra, prm, g, F, "hold_s lift", g_ref=g_ref))
        if sd is not None:
            rec["set_down"] = sd
            rec["fail"] = "hold weakened: set down"
            return rec
        p_up = p0 + UP * z
        rec.update({"h_lift_mm": round(z * 1e3, 1), "capped": bool(z >= h_lift - 1e-3), "lo_mm": lc.get("lo_mm")})
    else:
        for p, q in leg:
            yield pilot.action(p, q, servo_gap(pilot, F))
            g = key1_grip(env)
            if _sd_on(prm, "hold_s") and hold_weak(g, g_ref, prm):
                rec["set_down"] = yield from _hold_set_down(env, pilot, extra, prm, g, F, "hold_s lift",
                                                            g_ref=g_ref)
                rec["fail"] = "hold weakened: set down"
                return rec
    gmin = 9.0
    for _k in range(int(prm.get("t_hold", 1.0) / dt)):
        yield pilot.action(p_up, q0, servo_gap(pilot, F))
        g = key1_grip(env)
        gmin = min(gmin, min(g))
        if _sd_on(prm, "hold_s") and hold_weak(g, g_ref, prm):
            rec["set_down"] = yield from _hold_set_down(env, pilot, extra, prm, g, F, "hold_s hold", g_ref=g_ref)
            rec["fail"] = "hold weakened: set down"
            return rec
    extra.update({"lifted": True, "p_up": p_up, "q_up": q0, "carry_n": F})
    kp, R = key1_pose(env)
    low = {t: round((float(verts(p)[:, 2].min()) - TABLE_Z) * 1e3, 1) for t, p in parts(env).items()}
    if clear:       # the low hand-off's record
        rec["clear_mm"] = round(chain_low(env, "key1", _fixed_boxes(env)) * 1e3, 1)
    rec.update({"grip_now": [round(x, 2) for x in key1_grip(env)], "grip_min_hold": round(gmin, 2),
                "lows_mm": low, "t_hold_end": round(float(np1(env._ep_steps)[0]) * env.SIM_DT, 2),
                "peak": round(float(np1(env._peak_force)[0]), 2), "peak_raw": round(float(np1(env._peak_raw)[0]), 2)})
    rec["pinch"] = pinch_now(env, pilot, extra, prm)
    if not rec["pinch"]["ok"]:
        rec["fail"] = "strict hold check: " + ", ".join(rec["pinch"]["why"])
    return rec


def hand_contacts(env, top=10):
    """The hand's contacts now, summed per hand geom and part: [[geom, part, N]], the largest first
    (left/right_elastomer: the pads; left/right_aloha_frame: the frames; finger_joint1/2: the finger links; hand: the
    palm)."""
    out = []
    for pair, n, _at in contacts15(env, top=top + 6, who=("hand:",)):
        a, b = pair.split(" / ")
        h, o = (a, b) if a.startswith("hand:") else (b, a)
        if o.startswith("hand:") or n < 0.01:
            continue
        out.append([h[5:], o, n])
    return out[:top]


def log_pinch(env, where, xp, g, F=None):
    """The record of a pinch of key 1: where (pick: after the close; ramp: after the squeeze ramp to F), the station xp,
    key 1's share per finger (left, right; N) and the hand's contacts (hand_contacts)."""
    rec = {"t": _t(env), "where": where, "xp": xp, "k1": [round(x, 2) for x in g], "F": F,
           "contacts": hand_contacts(env)}
    return rec


def rp_release(env, pilot, back=0.02):
    """A weak pinch let go where it is: the fingers opened over 0.3 s to the gap plus 2 OPEN_CLEAR (at least 12
    mm: the approach gap) with the hand held, then the hand backed off `back` toward the wrist (straight up for a
    vertical pinch, along the hand's axis for a turned one) over 0.5 s, the fingers open."""
    p, q = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    g1 = float(pilot.gap_now())
    g_open = max(0.012, g1 + 2 * OPEN_CLEAR)
    m = max(2, int(0.3 / env.control_dt))
    for k in range(m):
        yield pilot.action(p, q, g1 + (g_open - g1) * smooth((k + 1) / m))
    a = unit(np.asarray(pilot._wrist()[0], float) - pilot.grasp_now())
    yield from go(pilot, p, p + a * back, q, q, 0.5, gap=g_open)


def pick14s_ex(env, pilot, extra, prm, excl):
    """pick14s with the stations in excl (m) left out of both sets (a set left empty is skipped); with excl
    empty, pick14s itself."""
    if not excl:
        rec = yield from pick14s(env, pilot, extra, prm)
        return rec

    def keep(xs):
        return tuple(x for x in xs if all(abs(x - e) > 1e-4 for e in excl))

    sa = keep(prm.get("st_a", (0.022, 0.020, 0.018, 0.016, 0.014, 0.012, 0.010)))
    sb = keep(prm.get("st_b", (0.026, 0.024, 0.022, 0.020, 0.018)))
    rec = {"tries": []}
    if sa:
        rec = yield from pick14(env, pilot, extra, dict(prm, pick_stations=sa))
        if rec.get("held"):
            rec["set"] = "a"
            return rec
    rec2 = {"tries": []}
    if sb:
        rec2 = yield from pick14(env, pilot, extra, dict(prm, pick_stations=sb))
    rec2["set"] = "b"
    rec2["first"] = rec
    return rec2


def pick14s(env, pilot, extra, prm):
    """pick14 with the stations up to st_a's (0.022) first and, if that holds nothing, again with st_b's (up to
    0.026): the smaller station where both would do."""
    p1 = dict(prm, pick_stations=tuple(prm.get("st_a", (0.022, 0.020, 0.018, 0.016, 0.014, 0.012, 0.010))))
    rec = yield from pick14(env, pilot, extra, p1)
    if rec.get("held"):
        rec["set"] = "a"
        return rec
    p2 = dict(prm, pick_stations=tuple(prm.get("st_b", (0.026, 0.024, 0.022, 0.020, 0.018))))
    rec2 = yield from pick14(env, pilot, extra, p2)
    rec2["set"] = "b"
    rec2["first"] = rec
    return rec2


K1_STATIONS = (0.026, 0.024, 0.022, 0.020, 0.018, 0.016, 0.014, 0.012, 0.010)


def k1_free(env, prm):
    """Key 1's free tip-end pinches now (geometry only): plan_pick14 over pick14s' stations, hits 0, grip at least
    grip_min: [(station, yaw, grip mm)], longest grip first."""
    plans = plan_pick14(env, dense(env), prm.get("free_stations", K1_STATIONS),
                        prm.get("yaws", (0.0, 10.0, -10.0, 20.0, -20.0)))
    return sorted([(b[2], b[3], round(-b[0][1] * 1e3, 1)) for b in plans
                   if b[0][0] == 0 and -b[0][1] >= prm.get("grip_min", 0.004)], key=lambda t: -t[2])


def cyc_order(env):
    """The parts in their (fixed) order round the band, from their hole angles: [tok, ...]."""
    toks = [t for t in parts(env) if t != "ring"]
    return sorted(toks, key=lambda t: band_angle(env, t))


def k1_nbrs(env):
    """Key 1's two neighbours round the band."""
    o = cyc_order(env)
    i = o.index("key1")
    return [o[(i - 1) % len(o)], o[(i + 1) % len(o)]]


def part_free(env, tok, prm):
    """A part's free far-end pinches now (pick_part's plan): [(station, yaw, grip mm)], longest grip first."""
    a, cen, half_len = part_axis(env, tok)
    st = [round(half_len - x, 4) for x in np.arange(prm.get("e_from_end", 0.006), half_len * 0.75, 0.002)]
    plans = plan_pick_part(env, tok, dense(env, skip=(tok,)), st, prm.get("e_yaws", (0.0, 10.0, -10.0, 20.0, -20.0)),
                           dz=prm.get("e_dz", 0.0005))
    return sorted([(b[2], b[3], round(-b[0][1] * 1e3, 1)) for b in plans
                   if b[0][0] == 0 and -b[0][1] >= prm.get("e_grip_min", 0.004)], key=lambda t: -t[2])


def e_route(env, pilot, extra, prm):
    """The E route: of key 1's neighbours round the band the one with a free far-end pinch (the most options; any
    free part if e_any; the hand turned to its face, pick_part_f, when no upright pinch is free) picked (pick_part),
    the chain hung from it (hang_e), laid down along its row with key 1 at the back (lay_e, e_drag_flip: key 1
    lands last, on top)."""
    nb = k1_nbrs(env)
    others = [t for t in parts(env) if t not in ("ring", "key1") and t not in nb]
    toks = nb + (others if prm.get("e_any", False) else [])
    opts = {t: part_free(env, t, prm) for t in toks}
    how = "v"
    rec = {"nbrs": nb, "n_free": {t: len(v) for t, v in opts.items()}}
    cand = [t for t in nb if opts[t]] or [t for t in others if opts.get(t)]
    if not cand and prm.get("e_tilted", True):
        opts = {t: part_free_f(env, t, prm) for t in toks}
        rec["n_free_f"] = {t: len(v) for t, v in opts.items()}
        cand = [t for t in nb if opts[t]] or [t for t in others if opts.get(t)]
        how = "f"
    if not cand:
        rec["fail"] = "no free neighbour"
        return rec
    tok = max(cand, key=lambda t: (t in nb, len(opts[t]), opts[t][0][2]))
    rec.update({"tok": tok, "how": how})
    p2 = dict(prm, tok=tok, e_drag_flip=prm.get("e_drag_flip", True))
    r1 = yield from (pick_part(env, pilot, extra, p2) if how == "v" else pick_part_f(env, pilot, extra, p2))
    rec["pick"] = {k: r1.get(k) for k in ("xp", "yaw", "tilt", "grip_ff", "grip_after", "held", "fail") if k in r1}
    if not r1.get("held"):
        rec["pick"]["tries"] = r1.get("tries")
    if not r1.get("held"):
        rec["fail"] = "E not picked"
        return rec
    r2 = yield from hang_e(env, pilot, extra, p2)
    rec["hang"] = {k: r2.get(k) for k in ("order", "grip_min_lift", "held", "fail") if k in r2}
    if "fail" in r2:
        # let go of whatever is left in the hand
        p, q = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
        for _k in range(int(0.3 / env.control_dt)):
            yield pilot.action(p, q, extra.get("held_g_open", 0.02) + 0.004)
        for kk in ("held_tok", "held_rel", "held_R", "held_g_open", "held_q"):
            extra.pop(kk, None)
        rec["fail"] = r2["fail"]
        return rec
    r3 = yield from lay_e(env, pilot, extra, p2)
    rec["lay"] = {k: r3.get(k) for k in ("order", "dir", "sgn", "behind", "hf_max", "warn", "fstop", "t_drag",
                                         "slow_steps", "apart", "lay_hang_mm") if k in r3}
    return rec


def finger_hits_f(P, c, u, v, n, half, margin=0.0006, h_lo=-0.0002):
    """finger_hits in a tilted hand's frame: n the hand's up (against the approach), u closing, v along the pads."""
    d = P - c
    lu, lv, h = d @ u, d @ v, d @ n
    m = (h >= h_lo) & (h <= FINGER_H) & (np.abs(lv) <= FINGER_HALF_W + FINGER_W_SLOPE * np.maximum(h, 0.0) + margin)
    lu, h = lu[m], h[m]
    inner = half - margin
    outer = half + G.OPEN_CLEAR + G.FINGER_TIP_T + G.FINGER_SLOPE * np.maximum(h, 0.0) + margin
    return int(((np.abs(lu) >= inner) & (np.abs(lu) <= outer)).sum())


def plan_pick_f(env, D, stations, yaws, dz=0.0005, tilt_max=40.0, tilt_frac=1.0):
    """Key 1's tip-end pinches with the hand turned to key 1's face: the approach along minus its face normal (turned
    back towards straight down by 1 - tilt_frac), the pads along the key (turned by yaw about the normal), closing
    across the blade, the fingertips TIP_OVER + dz off its lower face; the dense finger-volume check in the hand's
    frame and the fingertips' corners over the table.  [((hits, -grip), (fingertips' centre, u, v, n, half), xp,
    yaw, tilt deg)]"""
    part = env.keychain["key1"]
    p = np1(part.entity.get_pos())
    R = quat_to_mat(np1(part.entity.get_quat()))
    hulls = G._hulls(part)
    own = np.concatenate(hulls)
    own_d = np.concatenate([surface_points(H, 0.0008) for H in hulls])
    P = np.concatenate(list(D.values()) + [scene_points(env, p, 0.1)])
    nk = R[:, 2] * (1.0 if R[2, 2] >= 0 else -1.0)
    out = []
    for xp in stations:
        for yaw in yaws:
            n = unit(UP + (nk - UP) * tilt_frac)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(n @ UP)))))
            if tilt > tilt_max:
                continue
            v0 = R[:, 0] - n * float(R[:, 0] @ n)
            if np.linalg.norm(v0) < 0.3:
                continue
            v = axis_angle(n, math.radians(yaw)) @ unit(v0)
            u = np.cross(n, v)
            c = p + R @ np.array([xp, 0.0, 0.0])
            lu, lv, ln = (own - c) @ u, (own - c) @ v, (own - c) @ n
            under = np.abs(lv) <= G.PAD_HALF_W
            if under.sum() < 4:
                continue
            hi, lo = lu[under].max(), lu[under].min()
            du, dv = (own_d - c) @ u, (own_d - c) @ v
            ud = np.abs(dv) <= G.PAD_HALF_W
            e_hi = ud & (du >= hi - G.EDGE_TOL)
            e_lo = ud & (du <= lo + G.EDGE_TOL)
            if not e_hi.any() or not e_lo.any():
                continue
            grip = min(np.ptp(dv[e_hi]), np.ptp(dv[e_lo]))
            half = 0.5 * (hi - lo)
            cc = c + u * 0.5 * (hi + lo) + n * (float(ln[under].min()) - 0.0004 + G.TIP_OVER + dz)
            w = half + G.OPEN_CLEAR + G.FINGER_TIP_T
            corners = [cc + u * a * w + v * b * FINGER_HALF_W for a in (-1, 1) for b in (-1, 1)]
            z_min = min(float(q[2]) for q in corners)
            hits = finger_hits_f(P, cc, u, v, n, half)
            if z_min < TABLE_Z + G.TIP_OVER:
                hits += 100000
            out.append(((hits, -grip), (cc, u, v, n, half), xp, yaw, round(tilt, 1)))
    return out


def k1_free_f(env, prm, tilt_frac=1.0):
    plans = plan_pick_f(env, dense(env), prm.get("free_stations", K1_STATIONS),
                        prm.get("yaws", (0.0, 10.0, -10.0, 20.0, -20.0)), tilt_frac=tilt_frac,
                        tilt_max=prm.get("tilt_max", 40.0))
    return sorted([(b[2], b[3], round(-b[0][1] * 1e3, 1), b[4]) for b in plans
                   if b[0][0] == 0 and -b[0][1] >= prm.get("grip_min", 0.004)], key=lambda t: -t[2])


def pick_f(env, pilot, extra, prm):
    """pick14 with plan_pick_f (the hand turned to key 1's face, tilt_frac of the way): the free option with the
    longest edge contact, its hover (backed off along the hand's axis over the pile) and pinch inside the joint
    limits; guarded descent along the hand's axis, re-aim 12 mm off it, pinch.  Then the hand turned back to fingers
    down at the pinch (key 1 turns with it, off the pile: lifted f_lift first).  Sets pick14's extra keys."""
    dt = env.control_dt
    if "q7_ref" not in extra:
        ref_wrist(env, pilot, extra)
    p_s, q_s = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
    for _k in range(int(prm.get("t_rest", 2.0) / dt)):
        if _others_still(env) < 0.003:
            break
        yield pilot.action(p_s, q_s, prm.get("open_to", 0.03))
    stations = prm.get("free_stations", K1_STATIONS)
    yaws = prm.get("yaws", (0.0, 10.0, -10.0, 20.0, -20.0))
    tf = prm.get("tilt_frac", 1.0)
    f_guard = prm.get("f_guard", 3.0)
    rec = {"tries": []}
    tried = set()
    for _attempt in range(prm.get("pick_tries", 3)):
        pile_top = max(float(verts(p)[:, 2].max()) for p in parts(env).values())
        plans = plan_pick_f(env, dense(env), stations, yaws, tilt_frac=tf, tilt_max=prm.get("tilt_max", 40.0))
        p_w, nw, _, _ = wall(env)
        h0 = unit(horiz(key1_pose(env)[1][:, 0]))
        psi_tow = math.atan2(float(np.cross(h0, -nw) @ UP), float(h0 @ (-nw)))
        cands = sorted([b for b in plans if b[0][0] == 0 and -b[0][1] >= prm.get("grip_min", 0.004)],
                       key=lambda b: (b[0][1], b[2]))
        opts = []
        for (score, (c, u, _v, n, half), xp, yaw, tilt) in cands[:prm.get("n_cands", 8)]:
            for sk in (1.0, -1.0):
                if (xp, yaw, sk) in tried:
                    continue
                q = pilot.quat_for(-n, sk * u)
                gp = c + n * pilot.tip_reach
                d_h = max(prm.get("safe", 0.04), (pile_top + 0.012 - float(c[2])) / max(0.5, float(n[2])))
                hover = gp + n * d_h
                s_h = ik_near(env, pilot, hover, q, list(SEED_DOWN.values()))
                s_g = ik_near(env, pilot, gp, q, list(SEED_DOWN.values()))
                if not (s_h and s_g):
                    continue
                q7 = float(s_g[0][6])
                q7_end = q7 - psi_tow
                room = min(q7 - Q_LO[6], Q_HI[6] - q7, q7_end - Q_LO[6], Q_HI[6] - q7_end)
                if prm.get("q7_hard") and room < prm.get("q7_margin", 0.25):
                    continue
                opts.append((room < prm.get("q7_margin", 0.25), score[1], xp, -room, yaw, sk, q, c, u, n, half,
                             hover, s_h[0], tilt))
        if not opts:
            rec["tries"].append({"n_opts": 0, "n_free": len(cands),
                                 "best": [(b[2], b[3], b[4], b[0][0], round(-b[0][1] * 1e3, 1)) for b in
                                          sorted(plans, key=lambda b: b[0])[:6]]})
            return rec
        opts.sort(key=lambda o: (o[0], o[1], o[2], o[3]))
        _, sc1, xp, _, yaw, sk, q, c, u, n, half, hover, q_hover, tilt = opts[0]
        tried.add((xp, yaw, sk))
        g_open = 2.0 * (half + OPEN_CLEAR)
        gp = c + n * pilot.tip_reach
        start, q_s = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
        up = np.array([start[0], start[1], max(start[2], hover[2])])
        yield from go(pilot, start, up, q_s, q_s, 0.6, gap=g_open)
        yield from jtrap17(env, pilot, q_hover, gap=g_open)
        yield from pilot.reach(hover, q, g_open, timeout=0.8)
        t = {"xp": xp, "yaw": yaw, "sk": sk, "tilt": tilt, "half_mm": round(half * 1e3, 2),
             "grip_mm": round(-sc1 * 1e3, 1)}
        ok, at = yield from guarded(pilot, hover, gp + n * 0.012, q, g_open, prm.get("v_fast", 0.03), f_guard)
        t["fast_ok"] = ok
        if ok:
            again = {(b[2], b[3]): b for b in plan_pick_f(env, dense(env), (xp,), (yaw,), tilt_frac=tf,
                                                          tilt_max=prm.get("tilt_max", 40.0))}
            if (xp, yaw) in again:
                (s2, (c2, u2, v2, n2, half2), _, _, _) = again[(xp, yaw)]
                t.update({"re_hits": s2[0], "shift_mm": round(float(np.linalg.norm(c2 - c)) * 1e3, 2)})
                if s2[0] == 0 and np.linalg.norm(c2 - c) < prm.get("reaim_max", 0.008):
                    c, half, n = c2, half2, n2
                    q = pilot.quat_for(-n2, sk * u2 if float(u2 @ u) >= 0 else -sk * u2)
                    gp = c + n * pilot.tip_reach
                    g_open = 2.0 * (half + OPEN_CLEAR)
                    st = yield from fstep(pilot, go(pilot, at, gp + n * 0.012, pilot.last_q, q, 0.5, gap=g_open),
                                          F_STOP, "re-aim", t)      # the re-aim stopped at F_STOP
                    if st is not None:
                        ok, at = False, np.asarray(pilot.last_p)
                    else:
                        ok, at = yield from guarded(pilot, gp + n * 0.012, gp, q, g_open, prm.get("v_slow", 0.008),
                                                    f_guard)
                else:
                    ok = False
            else:
                ok = False
        t.update({"ok": ok, "hf": round(hf(pilot), 2)})
        rec["tries"].append(t)
        if not ok:
            back = np.asarray(pilot.last_p) + n * 0.02
            yield from go(pilot, pilot.last_p, back, pilot.last_q, pilot.last_q, 0.8, gap=g_open)
            continue
        touched = yield from safe_close(pilot, gp, q, g_open, prm.get("squeeze", 3.0), hold=0.15)
        p = gp + pilot.bias
        pilot.bias = np.zeros(3)
        fl = _finger_forces(pilot) if touched else [0.0, 0.0]
        kp, R = key1_pose(env)
        c_mid = c - n * float((c - kp) @ (R[:, 2] * (1.0 if R[2, 2] >= 0 else -1.0)))
        rel = R.T @ (c_mid - kp)
        rel[2] = 0.0
        rec.update({"xp": xp, "yaw": yaw, "sk": sk, "tilt": tilt, "grip_ff": [round(x, 2) for x in fl],
                    "gap_mm": round(pilot.gap_now() * 1e3, 2)})
        rec["held"] = bool(min(fl) > 0.5)
        if not rec["held"]:
            yield from back_open(pilot, p, p + n * 0.02, q, g_open)      # back off, then open
            continue
        # off the pile a little, then the hand turned back to fingers down about the pinch
        F = prm.get("hold_n", 3.0)
        p1 = p + UP * prm.get("f_lift", 0.012)
        yield from go(pilot, p, p1, q, q, 0.5, F=F)
        u_h = unit(horiz(quat_to_mat(q) @ pilot.closing_w))
        q_dn = pilot.quat_for(-UP, u_h)
        if tilt > 0.5 and prm.get("untilt_later"):
            extra["untilt_q"], extra["untilt_deg"] = q_dn, tilt
        elif tilt > 0.5:
            yield from go(pilot, p1, p1, q, q_dn, max(0.4, tilt / prm.get("w_untilt", 40.0)), F=F)
        extra.update({"pick_p": p1, "pick_q": q_dn, "pick_F": F, "rel": rel, "pick_xp": xp, "pick_tilt": tilt,
                      "pre_lift": prm.get("f_lift", 0.012)})
        rec["ff_after"] = [round(x, 2) for x in _finger_forces(pilot)]
        rec["held"] = bool(min(_finger_forces(pilot)) > 0.5)
        if rec["held"]:
            return rec
        extra.pop("rel", None)
        # up 2 cm in the orientation the hand has (still turned when the untilt was deferred), the gap held, then
        # open; the deferred untilt is void (nothing held)
        q_now = q if (tilt > 0.5 and prm.get("untilt_later")) else q_dn
        extra.pop("untilt_q", None)
        extra.pop("untilt_deg", None)
        yield from back_open(pilot, p1, p1 + UP * 0.02, q_now, g_open)
    return rec


ANY_STATIONS = tuple(round(x, 3) for x in np.arange(-0.020, 0.0261, 0.002))


def pick_any(env, pilot, extra, prm):
    """Key 1 pinched at any free station (pick14 over ANY_STATIONS, the longest edge contact first); it becomes
    the held part for hang_e / lay_k1 (pick14's final-grasp keys are dropped)."""
    p2 = dict(prm, pick_stations=prm.get("any_stations", ANY_STATIONS), squeeze=prm.get("e_squeeze", 3.0),
              q7_hard=prm.get("any_q7_hard", False))
    rec = yield from pick14(env, pilot, extra, p2)
    held = bool(rec.get("held"))
    for kk in ("pick_p", "pick_q", "pick_F", "rel", "pick_xp"):
        extra.pop(kk, None)
    if held:
        kp, R = part_frame(env, "key1")
        Rw = quat_to_mat(pilot._wrist()[1])
        extra.update({"held_tok": "key1", "held_rel": Rw.T @ (kp - pilot.grasp_now()), "held_R": Rw.T @ R,
                      "held_g_open": max(0.012, pilot.gap_now() + 2 * OPEN_CLEAR), "held_q": np.asarray(pilot.last_q)})
    else:
        rec["fail"] = "key 1 not picked"
    return rec


def lay_k1(env, pilot, extra, prm):
    """The chain hanging from key 1 (held): carried over e_spot less drag_len along key 1's tip direction, lowered
    until the lowest other part is 2 mm over the table, then on down drag_dz while moving drag_len along it (the
    rest trails behind key 1's hole), then on lay_on while key 1 comes down to e_drop over the table; let go, rise,
    settle.  Key 1 lies ahead of the rest, its tip end clear.
    The stops and the slowed drag and lay-on as lay_e's (lay_fstop, relieve_dz, lay_vdn, lay_vmax)."""
    if extra.get("held_tok") != "key1":
        return {"skipped": True}
    dt = env.control_dt
    F = prm.get("e_carry_n", 6.0)
    f_lay = prm.get("lay_fstop", 10.0)
    rec = {}

    def sq():
        return servo_gap(pilot, F)

    kp, R = key1_pose(env)
    d = horiz(R[:, 0])
    if np.linalg.norm(d) < 0.5 and "held_R" in extra:
        d = horiz(quat_to_mat(pilot._wrist()[1]) @ extra["held_R"][:, 0])
    d = unit(d)
    L, dz = prm.get("drag_len", 0.04), prm.get("drag_dz", 0.02)
    spot = np.array([*prm.get("e_spot", (0.40, -0.34)), TABLE_Z])
    rp = np1(env.ring_pose()[0])
    gp = np.asarray(pilot.last_p, float)
    q = np.asarray(pilot.last_q, float)
    off = gp - rp
    off[2] = 0.0
    start_xy = spot - d * L + off
    over = np.array([start_xy[0], start_xy[1], gp[2]])
    gp, over = yield from carry_rise(env, pilot, "key1", gp, over, q, F, prm, rec, extra)
    st = yield from fstep(pilot, fast_to(pilot, gp, over, q, q, servo_gap(pilot, F), prm.get("t_carry", 1.8), dt),
                          f_lay, "lay_k1 carry", rec)
    if st is not None:      # the lay goes on from where the carry stopped
        over = yield from relieve(pilot, q, sq, prm.get("relieve_dz", 0.003))
        st = None
    for k in range(int(prm.get("t_damp", 1.2) / dt)):
        yield pilot.action(over, q, servo_gap(pilot, F))
        if k * dt > 0.3 and _others_still(env, ("key1",)) < 0.01:
            break
    low, apart = hanging_low(env, "key1", prm, "lay_k1", rec)      # the hanging parts only
    down = over.copy()
    if low is not None:
        down[2] = over[2] - (low - TABLE_Z - 0.002)
    n = max(2, int(prm.get("t_down", 1.5) / dt))
    st = yield from seg63(env, pilot, over, down, q, sq, n * dt, f_lay, "lay_k1 down", rec, "key1", prm)
    peak = 0.0
    n_d = int(_lay_times(prm, L, dz) / dt)
    p = down + d * L - UP * dz
    if st is None:
        st = yield from seg63(env, pilot, down, p, q, sq, n_d * dt, f_lay, "lay_k1 drag", rec, "key1", prm)
    if st is None:
        Vh = verts(env.key)
        drop = max(0.0, float(Vh[:, 2].min()) - TABLE_Z - prm.get("e_drop", 0.002))
        on = prm.get("lay_on", 0.02)
        n = max(2, int(_lay_on_time(prm, on, drop) / dt))
        sl = lay_on_slow(env, pilot, "key1", apart, prm, rec, "lay_k1 on")
        st = yield from seg63(env, pilot, p, p + d * on - UP * drop, q, sq, n * dt, f_lay, "lay_k1 on", rec, "key1",
                              prm, slow_fn=sl)
        p = p + d * on - UP * drop
    if st is not None:      # the push let go at once; key 1 let go there
        p = yield from relieve(pilot, q, sq, prm.get("relieve_dz", 0.003))
        rec["fstop"] = st["where"]
    g0 = servo_gap(pilot, F)
    g_open = extra.get("held_g_open", 0.02) + 0.004
    m = int(0.3 / dt)
    for k in range(m):
        yield pilot.action(p, q, g0 + (g_open - g0) * smooth((k + 1) / m))
    up_p = p + UP * 0.05
    yield from fast_to(pilot, p, up_p, q, q, g_open, 0.6, dt)
    for k in range(int(prm.get("t_settle", 1.0) / dt)):
        yield pilot.action(up_p, q, g_open)
        if k * dt > 0.4 and _others_still(env) < 0.003:
            break
    for kk in ("held_tok", "held_rel", "held_R", "held_g_open", "held_q"):
        extra.pop(kk, None)
    rec.update({"dir": d.round(3).tolist(), "hf_max": round(max(peak, rec.pop("peak_hf", 0.0)), 2),
                "pile": pile_report(env), "t_drag": round(n_d * dt, 2)})
    return rec


def pick_any_f(env, pilot, extra, prm):
    """pick_f (the hand turned to key 1's face) at any free station; it becomes the held part (pick_f's final-grasp
    keys dropped)."""
    p2 = dict(prm, free_stations=prm.get("any_stations", ANY_STATIONS), squeeze=prm.get("e_squeeze", 3.0),
              hold_n=prm.get("e_squeeze", 3.0), q7_hard=prm.get("any_q7_hard", False), untilt_later=True)
    rec = yield from pick_f(env, pilot, extra, p2)
    held = bool(rec.get("held"))
    for kk in ("pick_p", "pick_q", "pick_F", "rel", "pick_xp", "pick_tilt", "pre_lift"):
        extra.pop(kk, None)
    if held:
        kp, R = part_frame(env, "key1")
        Rw = quat_to_mat(pilot._wrist()[1])
        extra.update({"held_tok": "key1", "held_rel": Rw.T @ (kp - pilot.grasp_now()), "held_R": Rw.T @ R,
                      "held_g_open": max(0.012, pilot.gap_now() + 2 * OPEN_CLEAR), "held_q": np.asarray(pilot.last_q)})
    else:
        rec["fail"] = "key 1 not picked (frame)"
    return rec


def _t(env):
    return round(float(np1(env._ep_steps)[0]) * env.SIM_DT, 2)


def _short(r, keys):
    return {k: r.get(k) for k in keys if isinstance(r, dict) and k in r}


def frame_force(env):
    """The contact force (N) on the two fingers' outer frames (hand:*aloha_frame* geoms) from anything not of the
    hand, summed over the contacts now."""
    names = _gnames(env)
    c = env.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
    ga, gb = np1(c["geom_a"]).ravel().astype(int), np1(c["geom_b"]).ravel().astype(int)
    f = np.linalg.norm(np1(c["force"]).reshape(-1, 3), axis=1)
    tot = 0.0
    for i in range(len(ga)):
        na, nb = names.get(int(ga[i]), "?"), names.get(int(gb[i]), "?")
        if (na.startswith("hand:") and "aloha_frame" in na and not nb.startswith("hand:")) or \
                (nb.startswith("hand:") and "aloha_frame" in nb and not na.startswith("hand:")):
            tot += float(f[i])
    return tot


def capped(env, pilot, gen, prm):
    """A recovery run with a force cap: stopped at the first control step in which the wrist bears more than rec_fcap
    (15 N: the larger of the end-of-step sample and the largest 10 ms mean inside the step; the guard stops the stage at
    30 N); then whatever the fingers hold is let go (opened 6 mm, at least 12 mm, over 0.3 s) and the hand backs up
    3 cm.  Returns the recovery's result, or {"fail": "force cap ..."}."""
    f_cap = prm.get("rec_fcap", 15.0)
    dt = env.control_dt
    while True:
        try:
            act = next(gen)
        except StopIteration as e:
            return e.value if isinstance(e.value, dict) else {"res": e.value}
        yield act
        f_end = hf(pilot)
        f = max(f_end, wrist_in_step(env))      # the 10 ms force inside the step, not only its end
        if f > f_cap:
            gen.close()
            f_fr = frame_force(env)
            rise_first = f_fr > prm.get("frame_rise_n", 3.0)
            p, q = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
            g1 = float(pilot.gap_now())
            g_open = max(0.012, g1 + 0.006)
            m = int(0.3 / dt)
            n = max(2, int(1.0 / dt))
            if rise_first:      # a finger's outer frame bears on a part: up 3 cm at the gap it has, then open
                for k in range(n):
                    yield pilot.action(p + UP * 0.03 * smooth((k + 1) / n), q, g1)
                for k in range(m):
                    yield pilot.action(p + UP * 0.03, q, g1 + (g_open - g1) * smooth((k + 1) / m))
            else:
                for k in range(m):
                    yield pilot.action(p, q, g1 + (g_open - g1) * smooth((k + 1) / m))
                for k in range(n):
                    yield pilot.action(p + UP * 0.03 * smooth((k + 1) / n), q, g_open)
            return {"fail": f"force cap {f:.1f} N"}


def settle(env, pilot, prm):
    """Before each check: the hand held still until the pile has stopped creeping (every part slower than settle_v,
    1 mm/s, for 3 steps) or settle_t (3 s) passed; returns the time waited (s)."""
    dt = env.control_dt
    p, q = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    g = float(pilot.gap_now())
    calm, waited = 0, 0
    for k in range(int(prm.get("settle_t", 3.0) / dt)):
        waited = k
        v = max(float(np.linalg.norm(np1(pp.entity.get_dofs_velocity())[:3])) for pp in parts(env).values())
        calm = calm + 1 if v < prm.get("settle_v", 0.001) else 0
        if calm >= 3:
            break
        yield pilot.action(p, q, g)
    return round(waited * dt, 2)


def plan_sweep63(env, pilot, prm):
    """The uncovering sweep aimed at the cover instead of key 1's tip end.  The cover is the part with the most points
    over key 1's blade (cover15); its centre is the middle of those points.  The closed fingers (gap sweep_gap), their
    width along key 1 and centred on the cover's centre (or shifted along key 1 by sw_shifts), sweep across key 1 (along
    b, horizontal) towards the side the cover's centre lies on (away from key 1's axis; the other side second).  The
    hand is pitched about b so that the fingertips' edge runs along key 1's own slope (sw_tilt; at most sw_tilt_max
    deg): their tips sw_clear over key 1's highest point under the whole sweep and at least sw_engage under the cover's
    top at its near edge, heights taken square to that edge (n_up), so the fingers push the cover's edge, not key 1, all
    along the corridor.  From sw_gap0 short of the cover's near edge (the fingers' volume there free of every part,
    key 1 and the cover included) to sw_past beyond key 1's far edge; hover, start and end inside the joint limits.
    Returns the plan, or {"fail": ...} with the reasons."""
    cov = cover15(env)
    if not cov:
        return {"fail": "no cover"}
    tok = max(cov, key=lambda t: cov[t])
    kp, R = key1_pose(env)
    s = 1.0 if R[2, 2] >= 0 else -1.0
    a = unit(horiz(R[:, 0]))
    b = np.cross(UP, a)
    # the fingertips' edge along key 1's slope: v along key 1's axis (square to b), n_up square to both, upward
    v = R[:, 0] - b * float(R[:, 0] @ b)
    v = unit(v if float(v @ a) >= 0 else -v)
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, float(v @ UP)))))
    if not prm.get("sw_tilt", True) or abs(tilt) > prm.get("sw_tilt_max", 30.0):
        v = a
        tilt = 0.0 if not prm.get("sw_tilt", True) else tilt
    n_up = unit(np.cross(b, v))
    if float(n_up @ UP) < 0:
        n_up = -n_up
    Vc = verts(parts(env)[tok])
    Lc = (Vc - kp) @ R
    m = (Lc[:, 0] > 0.004) & (Lc[:, 0] < 0.026) & (np.abs(Lc[:, 1]) < 0.006) & (Lc[:, 2] * s > 0)
    c_cov = Vc[m].mean(0)
    off = float((c_cov - kp) @ b)
    if abs(off) < 0.001:
        off = float((Vc.mean(0) - kp) @ b)
    side0 = 1.0 if off >= 0 else -1.0
    Vk = verts(parts(env)["key1"])
    gap = prm.get("sweep_gap", 0.004)
    lead = 0.5 * gap + G.OPEN_CLEAR + G.FINGER_TIP_T + 0.0006       # the fingers' volume ahead of their centre
    w = FINGER_HALF_W + prm.get("sw_wmargin", 0.002)
    P = np.concatenate(list(dense(env, skip=()).values()) + [scene_points(env, c_cov, 0.1)])
    tried = []
    for side in (side0, -side0):
        bs = b * side
        for sh in prm.get("sw_shifts", (0.0, 0.004, -0.004, 0.008, -0.008)):
            cc = c_cov + v * sh
            ka, kb, kh = (Vk - cc) @ v, (Vk - cc) @ bs, (Vk - cc) @ n_up
            ca, cb, ch = (Vc - cc) @ v, (Vc - cc) @ bs, (Vc - cc) @ n_up
            mc = np.abs(ca) <= w
            if mc.sum() < 4:
                tried.append({"side": side, "shift_mm": sh * 1e3, "why": "cover not under the fingers"})
                continue
            b_near = float(cb[mc].min())
            mk = np.abs(ka) <= w
            b_far = float(kb[mk].max()) if mk.any() else b_near
            b0 = b_near - lead - prm.get("sw_gap0", 0.003)
            b1 = max(b_far, b_near) + prm.get("sw_past", 0.008)
            mk_path = mk & (kb >= b0 - lead) & (kb <= b1 + lead)
            h_k1 = float(kh[mk_path].max()) if mk_path.any() else float(((np.array([0, 0, TABLE_Z]) - cc) @ n_up))
            h_f = h_k1 + prm.get("sw_clear", 0.0008)
            near = mc & (cb <= b_near + prm.get("sw_edge", 0.004))
            engage = float(ch[near].max()) - h_f
            o = {"side": side, "shift_mm": round(sh * 1e3, 1), "engage_mm": round(engage * 1e3, 2),
                 "tilt_deg": round(tilt, 1)}
            if engage < prm.get("sw_engage", 0.0008):
                o["why"] = "cover too thin over key 1"
                tried.append(o)
                continue
            c0 = cc + bs * b0 + n_up * h_f
            c1 = cc + bs * b1 + n_up * h_f
            # the fingertips' lowest points (the ends of their edge along v) over the table
            if min(float((c0 + v * sg * FINGER_HALF_W)[2]) for sg in (-1, 1)) < TABLE_Z + G.TIP_OVER:
                o["why"] = "tips into the table"
                tried.append(o)
                continue
            o["z_f_mm"] = round((float(c0[2]) - TABLE_Z) * 1e3, 2)
            hits = finger_hits_f(P, c0, b, v, n_up, 0.5 * gap)
            o["start_hits"] = hits
            if hits > prm.get("sweep_hits_max", 0):
                o["why"] = "start not free"
                tried.append(o)
                continue
            g0, g1 = c0 + n_up * pilot.tip_reach, c1 + n_up * pilot.tip_reach
            hover = g0 + n_up * prm.get("sweep_hover", 0.04)
            q = q_hover = None
            for sk in (1.0, -1.0):
                qq = pilot.quat_for(-n_up, sk * b)
                s_h = ik_near(env, pilot, hover, qq, list(SEED_DOWN.values()))
                if s_h and ik_near(env, pilot, g0, qq, list(SEED_DOWN.values())) and \
                        ik_near(env, pilot, g1, qq, list(SEED_DOWN.values())):
                    q, q_hover = qq, s_h[0]
                    break
            if q is None:
                o["why"] = "no IK"
                tried.append(o)
                continue
            o.update({"tok": tok, "c0": c0, "c1": c1, "g0": g0, "g1": g1, "hover": hover, "q": q, "q_hover": q_hover,
                      "gap": gap, "travel_mm": round((b1 - b0) * 1e3, 1), "b_near_mm": round(b_near * 1e3, 1),
                      "b_far_mm": round(b_far * 1e3, 1), "off_mm": round(off * 1e3, 1), "tried": tried})
            return o
    why = {t.get("why") for t in tried}
    return {"fail": "no cover push IK" if why == {"no IK"} else "no free cover push", "tok": tok, "tried": tried}


def sweep_bands(cv, cb, ch, h_f, w_f, band, edge):
    """The cover's height over the fingertips' plane at its near edge, band by band along the fingertips' edge: the
    bands (about band wide) tile |v| <= w_f; in each, the cover's near edge is its nearest point along the push (b) in
    that band and its top the highest point within edge of it.  Returns [(v_mid, top - h_f or None)] (m)."""
    n = max(1, int(round(2.0 * w_f / band)))
    bw = 2.0 * w_f / n
    rows = []
    for k in range(n):
        lo = -w_f + k * bw
        m = (cv >= lo) & (cv < lo + bw)
        if not m.any():
            rows.append((lo + 0.5 * bw, None))
            continue
        b_n = float(cb[m].min())
        near = m & (cb <= b_n + edge)
        rows.append((lo + 0.5 * bw, float(ch[near].max()) - h_f))
    return rows


def plan_sweep64(env, pilot, prm):
    """plan_sweep63 with its engagement measured where the fingers are.  On seed 2 plan_sweep63's 1.34 mm was the
    cover's highest point near the corridor's nearest cover point (the corridor 15.7 mm each side, the finger 13.7):
    key 2 crossed the corridor skewed (its near edge 11.6 mm from the start at one end of the corridor, 24 mm at the
    other) and only at that end did it lie on key 1; at the start pose (reached to 0.05 mm, 0.02 deg) the hand's lowest
    points were where the plan put them (-0.02 mm in every band), and key 2's near edge was 0.5-1.9 mm under them over v
    -16..+8 mm, so the push met nothing.  Here the cover's near-edge top is taken band by band (sweep_bands: sw_band
    2 mm, within sw_edge of each band's own near edge, the cover as dense hull points) over the fingers' own width less
    a corner (FINGER_HALF_W - sw_corner, 12.2 mm), and a corridor needs at least sw_span (5 mm) of bands sw_engage
    (0.8 mm) or more over the tips.  Every side and shift (sw_shifts: 0, +-4, +-8, +-12 mm) is scored first; they are
    tried widest engaged first (then the smaller shift, the cover's side first), each through plan_sweep63's checks (the
    tips over the table, the start free, IK).
    Key 1's clearance (sw_clear over its highest point along the path, the corridor FINGER_HALF_W + sw_wmargin), the
    start, the lead and the end as plan_sweep63."""
    cov = cover15(env)
    if not cov:
        return {"fail": "no cover"}
    tok = max(cov, key=lambda t: cov[t])
    kp, R = key1_pose(env)
    s = 1.0 if R[2, 2] >= 0 else -1.0
    a = unit(horiz(R[:, 0]))
    b = np.cross(UP, a)
    v = R[:, 0] - b * float(R[:, 0] @ b)
    v = unit(v if float(v @ a) >= 0 else -v)
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, float(v @ UP)))))
    if not prm.get("sw_tilt", True) or abs(tilt) > prm.get("sw_tilt_max", 30.0):
        v = a
        tilt = 0.0 if not prm.get("sw_tilt", True) else tilt
    n_up = unit(np.cross(b, v))
    if float(n_up @ UP) < 0:
        n_up = -n_up
    Vc = verts(parts(env)[tok])
    Lc = (Vc - kp) @ R
    m = (Lc[:, 0] > 0.004) & (Lc[:, 0] < 0.026) & (np.abs(Lc[:, 1]) < 0.006) & (Lc[:, 2] * s > 0)
    c_cov = Vc[m].mean(0)
    off = float((c_cov - kp) @ b)
    if abs(off) < 0.001:
        off = float((Vc.mean(0) - kp) @ b)
    side0 = 1.0 if off >= 0 else -1.0
    Vk = verts(parts(env)["key1"])
    gap = prm.get("sweep_gap", 0.004)
    lead = 0.5 * gap + G.OPEN_CLEAR + G.FINGER_TIP_T + 0.0006
    w = FINGER_HALF_W + prm.get("sw_wmargin", 0.002)
    w_f = FINGER_HALF_W - prm.get("sw_corner", 0.0015)
    band, edge = prm.get("sw_band", 0.002), prm.get("sw_edge", 0.004)
    need, span = prm.get("sw_engage", 0.0008), prm.get("sw_span", 0.005)
    Dn = dense(env, skip=())
    Dc = Dn[tok]
    P = np.concatenate(list(Dn.values()) + [scene_points(env, c_cov, 0.1)])
    cands, tried = [], []
    for side in (side0, -side0):
        bs = b * side
        for sh in prm.get("sw_shifts", (0.0, 0.004, -0.004, 0.008, -0.008, 0.012, -0.012)):
            cc = c_cov + v * sh
            ka, kb, kh = (Vk - cc) @ v, (Vk - cc) @ bs, (Vk - cc) @ n_up
            ca, cb, ch = (Vc - cc) @ v, (Vc - cc) @ bs, (Vc - cc) @ n_up
            mc = np.abs(ca) <= w
            o = {"side": side, "shift_mm": round(sh * 1e3, 1), "tilt_deg": round(tilt, 1)}
            if mc.sum() < 4:
                tried.append(dict(o, why="cover not under the fingers"))
                continue
            b_near = float(cb[mc].min())
            mk = np.abs(ka) <= w
            b_far = float(kb[mk].max()) if mk.any() else b_near
            b0 = b_near - lead - prm.get("sw_gap0", 0.003)
            b1 = max(b_far, b_near) + prm.get("sw_past", 0.008)
            mk_path = mk & (kb >= b0 - lead) & (kb <= b1 + lead)
            h_k1 = float(kh[mk_path].max()) if mk_path.any() else float(((np.array([0, 0, TABLE_Z]) - cc) @ n_up))
            h_f = h_k1 + prm.get("sw_clear", 0.0008)
            near = mc & (cb <= b_near + edge)
            o["engage_max_mm"] = round((float(ch[near].max()) - h_f) * 1e3, 2)
            dv, db, dh = (Dc - cc) @ v, (Dc - cc) @ bs, (Dc - cc) @ n_up
            md = (np.abs(dv) <= w_f) & (db >= b0) & (db <= b1 + lead)
            rows = sweep_bands(dv[md], db[md], dh[md], h_f, w_f, band, edge)
            bw = 2.0 * w_f / len(rows)
            ok_b = [r for r in rows if r[1] is not None and r[1] >= need]
            o.update({"span_mm": round(len(ok_b) * bw * 1e3, 1),
                      "engage_mm": round(max([r[1] for r in rows if r[1] is not None] or [-1.0]) * 1e3, 2),
                      "bands_mm": [[round(r[0] * 1e3, 1), None if r[1] is None else round(r[1] * 1e3, 2)]
                                   for r in rows]})
            if len(ok_b) * bw < span - 1e-9:
                tried.append(dict(o, why="cover too thin over key 1"))
                continue
            cands.append((-len(ok_b), abs(sh), side != side0, o, cc, bs, b0, b1, b_near, b_far, h_f))
    cands.sort(key=lambda c: c[:3])
    for _, _, _, o, cc, bs, b0, b1, b_near, b_far, h_f in cands:
        c0 = cc + bs * b0 + n_up * h_f
        c1 = cc + bs * b1 + n_up * h_f
        if min(float((c0 + v * sg * FINGER_HALF_W)[2]) for sg in (-1, 1)) < TABLE_Z + G.TIP_OVER:
            tried.append(dict(o, why="tips into the table"))
            continue
        o["z_f_mm"] = round((float(c0[2]) - TABLE_Z) * 1e3, 2)
        hits = finger_hits_f(P, c0, b, v, n_up, 0.5 * gap)
        o["start_hits"] = hits
        if hits > prm.get("sweep_hits_max", 0):
            tried.append(dict(o, why="start not free"))
            continue
        g0, g1 = c0 + n_up * pilot.tip_reach, c1 + n_up * pilot.tip_reach
        hover = g0 + n_up * prm.get("sweep_hover", 0.04)
        q = q_hover = None
        for sk in (1.0, -1.0):
            qq = pilot.quat_for(-n_up, sk * b)
            s_h = ik_near(env, pilot, hover, qq, list(SEED_DOWN.values()))
            if s_h and ik_near(env, pilot, g0, qq, list(SEED_DOWN.values())) and \
                    ik_near(env, pilot, g1, qq, list(SEED_DOWN.values())):
                q, q_hover = qq, s_h[0]
                break
        if q is None:
            tried.append(dict(o, why="no IK"))
            continue
        o.update({"tok": tok, "c0": c0, "c1": c1, "g0": g0, "g1": g1, "hover": hover, "q": q, "q_hover": q_hover,
                  "gap": gap, "travel_mm": round((b1 - b0) * 1e3, 1), "b_near_mm": round(b_near * 1e3, 1),
                  "b_far_mm": round(b_far * 1e3, 1), "off_mm": round(off * 1e3, 1), "tried": tried,
                  "plan": 64})
        return o
    why = {t.get("why") for t in tried}
    return {"fail": "no cover push IK" if why == {"no IK"} else "no free cover push", "tok": tok, "tried": tried}


def plan_sweep(env, pilot, prm):
    """plan_sweep64 (sw_plan 64, the default) or plan_sweep63 (sw_plan 63)."""
    return plan_sweep63(env, pilot, prm) if prm.get("sw_plan", 64) == 63 else plan_sweep64(env, pilot, prm)


def sweep63(env, pilot, extra, prm):
    """The uncovering sweep moving the cover off key 1 (plan_sweep63) instead of sweep15's pass over key 1's tip end,
    which on seed 2 left key 2 on key 1 twice and moved key 1 (1.7-1.8 mm).  Skipped when key 1 has a free tip-end
    pinch.  Up clear, a joint path to the hover (stopped at F_STOP), down at v_slow to the start (stopped at f_guard),
    the push at v_sweep (stopped at f_sweep, or when a finger touches key 1: sw_k1_n), up 4 cm, a short wait; then the
    cover's and key 1's moves."""
    stations = prm.get("pick_stations", (0.030, 0.028, 0.026, 0.024, 0.022, 0.020, 0.018, 0.016))
    yaws = prm.get("yaws", (0.0, 10.0, -10.0, 20.0, -20.0))
    free = [b for b in plan_pick14(env, dense(env), stations, yaws) if b[0][0] == 0 and -b[0][1] >= prm.get("grip_min",
                                                                                                            0.005)]
    rec = {"free_before": len(free), "cover_before": cover15(env)}
    if free:
        rec["skip"] = True
        return rec
    pl = plan_sweep(env, pilot, prm)
    rec["plan"] = {k: v for k, v in pl.items() if not isinstance(v, np.ndarray) and k != "tried"}
    rec["tried"] = pl.get("tried")
    if "fail" in pl:
        rec["fail"] = pl["fail"]
        return rec
    tok = pl["tok"]
    rec.update({k: pl[k] for k in ("tok", "side", "shift_mm", "z_f_mm", "engage_mm", "tilt_deg")})
    kp0 = key1_pose(env)[0]
    cp0 = np1(parts(env)[tok].entity.get_pos())
    q, gap = pl["q"], pl["gap"]
    start = np.asarray(pilot.last_p, float)
    up = np.array([start[0], start[1], max(start[2], pl["hover"][2])])
    yield from go(pilot, start, up, pilot.last_q, pilot.last_q, 0.5, gap=gap)
    st = yield from fstep(pilot, jtrap17(env, pilot, pl["q_hover"], gap=gap), F_STOP, "sweep63 path", rec)
    if st is None:
        yield from pilot.reach(pl["hover"], q, gap, timeout=0.8)
        ok, at, why = yield from guarded63(pilot, pl["hover"], pl["g0"], q, gap, prm.get("v_slow", 0.01),
                                           prm.get("f_guard", 3.0))
        rec["down_ok"] = ok
        if ok:
            k1_max = [0.0]

            def touch():
                g = max(key1_grip(env))
                k1_max[0] = max(k1_max[0], g)
                return f"key 1 touched {g:.2f} N" if g > prm.get("sw_k1_n", 0.3) else None
            ok, at, why = yield from guarded63(pilot, pl["g0"], pl["g1"], q, gap, prm.get("v_sweep", 0.01),
                                               prm.get("f_sweep", 6.0), touch)
            rec.update({"sweep_ok": ok, "k1_touch": round(k1_max[0], 2)})
        if why:
            rec["why"] = why
    else:
        at = np.asarray(pilot.last_p, float)
        q = np.asarray(pilot.last_q, float)
        rec["fail"] = "sweep path stopped"
    p_at = np.asarray(at, float)
    yield from go(pilot, p_at, p_at + UP * 0.04, q, q, 0.6, gap=gap)
    for _k in range(int(0.5 / env.control_dt)):
        yield pilot.action(p_at + UP * 0.04, q, gap)
    free = [b for b in plan_pick14(env, dense(env), stations, yaws) if b[0][0] == 0 and -b[0][1] >= prm.get("grip_min",
                                                                                                            0.005)]
    rec.update({"free_after": len(free), "cover_after": cover15(env),
                "key1_moved_mm": round(float(np.linalg.norm(key1_pose(env)[0] - kp0)) * 1e3, 1),
                "cover_moved_mm": round(float(np.linalg.norm(np1(parts(env)[tok].entity.get_pos()) - cp0)) * 1e3, 1),
                "peak": round(float(np1(env._peak_force)[0]), 2)})
    return rec


def part_frame_axis(env, tok):
    """A part's face normal (its local z, turned up), its long axis in the face (local x, pointing away from the
    ring's centre), its vertex centroid and half length along that axis."""
    p = parts(env)[tok]
    R = quat_to_mat(np1(p.entity.get_quat()))
    nk = R[:, 2] * (1.0 if R[2, 2] >= 0 else -1.0)
    V = verts(p)
    c = V.mean(0)
    a = unit(R[:, 0] - nk * float(R[:, 0] @ nk))
    rc = np1(env.ring_pose()[0])
    if float((rc - c) @ a) > 0:
        a = -a
    return nk, a, c, float(((V - c) @ a).max())


def plan_pick_pf(env, tok, D, stations, yaws, dz=0.0005, tilt_max=40.0, tilt_frac=1.0):
    """plan_pick_f for any part: the hand turned to its face (tilt_frac of the way), stations measured along its
    in-face long axis from its centroid (towards its far end).  [((hits, -grip), (c, u, v, n, half), xp, yaw,
    tilt)]"""
    part = parts(env)[tok]
    hulls = G._hulls(part)
    own = np.concatenate(hulls)
    own_d = np.concatenate([surface_points(H, 0.0008) for H in hulls])
    nk, a, cen, half_len = part_frame_axis(env, tok)
    P = np.concatenate(list(D.values()) + [scene_points(env, cen, 0.1)])
    out = []
    n = unit(UP + (nk - UP) * tilt_frac)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(n @ UP)))))
    if tilt > tilt_max:
        return out
    for xp in stations:
        for yaw in yaws:
            v0 = a - n * float(a @ n)
            if np.linalg.norm(v0) < 0.3:
                continue
            v = axis_angle(n, math.radians(yaw)) @ unit(v0)
            u = np.cross(n, v)
            c = cen + a * xp
            lu, lv, ln = (own - c) @ u, (own - c) @ v, (own - c) @ n
            under = np.abs(lv) <= G.PAD_HALF_W
            if under.sum() < 4:
                continue
            hi, lo = lu[under].max(), lu[under].min()
            du, dv = (own_d - c) @ u, (own_d - c) @ v
            ud = np.abs(dv) <= G.PAD_HALF_W
            e_hi = ud & (du >= hi - G.EDGE_TOL)
            e_lo = ud & (du <= lo + G.EDGE_TOL)
            if not e_hi.any() or not e_lo.any():
                continue
            grip = min(np.ptp(dv[e_hi]), np.ptp(dv[e_lo]))
            half = 0.5 * (hi - lo)
            cc = c + u * 0.5 * (hi + lo) + n * (float(ln[under].min()) - 0.0004 + G.TIP_OVER + dz)
            w = half + G.OPEN_CLEAR + G.FINGER_TIP_T
            corners = [cc + u * s1 * w + v * s2 * FINGER_HALF_W for s1 in (-1, 1) for s2 in (-1, 1)]
            hits = finger_hits_f(P, cc, u, v, n, half)
            if min(float(q[2]) for q in corners) < TABLE_Z + G.TIP_OVER:
                hits += 100000
            out.append(((hits, -grip), (cc, u, v, n, half), xp, yaw, round(tilt, 1)))
    return out


def part_free_f(env, tok, prm, tilt_frac=1.0):
    nk, a, cen, half_len = part_frame_axis(env, tok)
    st = [round(half_len - x, 4) for x in np.arange(prm.get("e_from_end", 0.006), half_len * 0.75, 0.002)]
    plans = plan_pick_pf(env, tok, dense(env, skip=(tok,)), st, prm.get("e_yaws", (0.0, 10.0, -10.0, 20.0, -20.0)),
                         dz=prm.get("e_dz", 0.0005), tilt_frac=tilt_frac, tilt_max=prm.get("tilt_max", 40.0))
    return sorted([(b[2], b[3], round(-b[0][1] * 1e3, 1), b[4]) for b in plans
                   if b[0][0] == 0 and -b[0][1] >= prm.get("e_grip_min", 0.004)], key=lambda t: -t[2])


RING_R_OUT = 0.013


def plan_ring_face(env, prm):
    """The ring's band pinched on its flat faces at its top (the kit's hanging pinch): the closing axis along the
    ring's normal, the hand's axis along the ring's in-plane up (tilt from vertical = 90 deg less the ring's tilt
    from flat), the pads' width along the band's tangent there, turned by the yaws about the hand's axis, the
    fingertips rf_depth under the band's top; the finger volumes checked against the other parts and the table.
    [((hits, -depth), (fingertips' centre, u, v, n, half), yaw, tilt)]"""
    rc, rR = np1(env.ring_pose()[0]), np1(env.ring_pose()[1]).reshape(3, 3)
    nR = rR[:, 2]
    n_top = UP - nR * float(UP @ nR)
    if np.linalg.norm(n_top) < 0.3:
        return []
    n_top = unit(n_top)
    t_top = np.cross(nR, n_top)
    V = verts(env.ring)
    P = np.concatenate(list(dense(env, skip=("ring",)).values()) + [scene_points(env, rc, 0.1)])
    out = []
    for phi in prm.get("rf_phis", (0.0, 20.0, -20.0, 40.0, -40.0)):
        n = unit(math.cos(math.radians(phi)) * n_top + math.sin(math.radians(phi)) * t_top)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(n @ UP)))))
        if tilt > prm.get("rf_tilt_max", 45.0):
            continue
        for depth in prm.get("rf_depths", (0.006, 0.008)):
            u = nR
            v = np.cross(n, u)
            yaw = phi
            cc = rc + n * (RING_R_OUT - depth)
            lu, lv, ln = (V - cc) @ u, (V - cc) @ v, (V - cc) @ n
            m = (ln >= 0) & (np.abs(lv) <= G.PAD_HALF_W)
            if m.sum() < 4:
                continue
            hi, lo = lu[m].max(), lu[m].min()
            cc = cc + u * 0.5 * (hi + lo)
            half = 0.5 * (hi - lo)
            w = half + G.OPEN_CLEAR + G.FINGER_TIP_T
            corners = [cc + u * s1 * w + v * s2 * FINGER_HALF_W for s1 in (-1, 1) for s2 in (-1, 1)]
            hits = finger_hits_f(P, cc, u, v, n, half)
            if min(float(q[2]) for q in corners) < TABLE_Z + G.TIP_OVER:
                hits += 100000
            out.append(((hits, -depth), (cc, u, v, n, half), yaw, round(tilt, 1)))
    return out


def _side_load(env, side_axis, c, half_k, reach=0.02, x_rng=(0.004, 0.034)):
    """How many of the other parts' vertices lie beside key 1's tip end on the + side of side_axis (within reach of
    its edge, over x_rng of its blade), and on the - side."""
    kp, R = key1_pose(env)
    out = [0, 0]
    for tok, p in parts(env).items():
        if tok == "key1":
            continue
        V = verts(p)
        L = (V - kp) @ R
        m = (L[:, 0] > x_rng[0]) & (L[:, 0] < x_rng[1])
        s = (V[m] - c) @ side_axis
        out[0] += int(((s > half_k) & (s < half_k + reach)).sum())
        out[1] += int(((s < -half_k) & (s > -half_k - reach)).sum())
    return out


def k1_swing(env, pilot, extra, prm):
    """Key 1's tip end swung sideways about its hole: the closed fingers (sw_gap), their width along its blade, come
    down on its top at station sw_x until the hand bears sw_touch (guarded), then slide sw_d across its axis towards
    the side with fewer other parts beside it (or sw_side), sw_dz under the touch height (stopped at sw_fmax), rise
    and let the pile settle."""
    rec = {}
    kp, R = key1_pose(env)
    a = unit(horiz(R[:, 0]))
    b = np.cross(UP, a)
    xs = prm.get("sw_x", 0.022)
    c = kp + R @ np.array([xs, 0.0, 0.0])
    L = (verts(env.key) - kp) @ R
    m = (L[:, 0] > xs - 0.012) & (L[:, 0] < xs + 0.012)
    Vk = verts(env.key)[m]
    top = float(Vk[:, 2].max())
    half_k = float(np.abs((Vk - c) @ b).max())
    load = _side_load(env, b, c, half_k)
    side = prm.get("sw_side") or (1.0 if load[0] <= load[1] else -1.0)
    rec.update({"load": load, "side": side, "top_mm": round((top - TABLE_Z) * 1e3, 1)})
    gap = prm.get("sw_gap", 0.004)
    q = None
    p_top = np.array([c[0], c[1], top]) + UP * pilot.tip_reach
    hover = p_top + UP * prm.get("sw_hover", 0.04)
    p_end = p_top + b * side * prm.get("sw_d", 0.026)
    for sk in (1.0, -1.0):
        qq = pilot.quat_for(-UP, sk * b)
        s_h = ik_near(env, pilot, hover, qq, list(SEED_DOWN.values()))
        if s_h and ik_near(env, pilot, p_top, qq, list(SEED_DOWN.values())) and ik_near(
                env, pilot, p_end, qq, list(SEED_DOWN.values())):
            q, q_hover = qq, s_h[0]
            break
    if q is None:
        rec["fail"] = "no swing IK"
        return rec
    start = np.asarray(pilot.last_p)
    up = np.array([start[0], start[1], max(start[2], hover[2])])
    yield from go(pilot, start, up, pilot.last_q, pilot.last_q, 0.5, gap=gap)
    yield from jtrap17(env, pilot, q_hover, gap=gap)
    yield from pilot.reach(hover, q, gap, timeout=0.8)
    ok, at = yield from guarded(pilot, hover, p_top - UP * prm.get("sw_below", 0.004), q, gap,
                                prm.get("v_slow", 0.008), prm.get("sw_touch", 1.5))
    rec["touched"] = not ok
    if ok:
        rec["fail"] = "key 1 not touched"
        yield from go(pilot, at, at + UP * 0.04, q, q, 0.6, gap=gap)
        return rec
    p0 = at - UP * prm.get("sw_dz", 0.0005)
    p1 = p0 + b * side * prm.get("sw_d", 0.026)
    ok2, at2 = yield from guarded(pilot, p0, p1, q, gap, prm.get("v_sweep", 0.01), prm.get("sw_fmax", 8.0))
    rec["slide_ok"] = ok2
    yield from go(pilot, at2, at2 + UP * 0.04, q, q, 0.6, gap=gap)
    for k in range(int(0.6 / env.control_dt)):
        yield pilot.action(at2 + UP * 0.04, q, gap)
        if k * env.control_dt > 0.3 and _others_still(env) < 0.003:
            break
    kp2, R2 = key1_pose(env)
    rec.update({"key1_moved_mm": round(float(np.linalg.norm(kp2 - kp)) * 1e3, 1),
                "yaw_change_deg": round(math.degrees(math.atan2(float(np.cross(a, unit(horiz(R2[:, 0]))) @ UP),
                                                                float(a @ unit(horiz(R2[:, 0]))))), 1),
                "hf_end": round(hf(pilot), 2)})
    return rec


def ring_face_pick(env, pilot, extra, prm):
    """The ring picked by its band's flat faces (plan_ring_face's free option, deepest first, both its hover and
    pinch inside the joint limits): guarded descent along the hand's axis, close squeezing rf_squeeze per finger,
    off the pile f_lift, the hand turned back to fingers down about the pinch (the ring comes upright).  The ring
    becomes the held part (held_* keys) for hang_e / lay_e."""
    rec = {"tries": []}
    plans = plan_ring_face(env, prm)
    cands = sorted([b for b in plans if b[0][0] == 0], key=lambda b: (b[0][1], abs(b[2])))
    rec["n_free"] = len(cands)
    if not cands:
        rec["fail"] = "no free ring face pinch"
        rec["best"] = sorted([(b[0][0], b[2], b[3]) for b in plans])[:4]
        return rec
    pile_top = max(float(verts(p)[:, 2].max()) for p in parts(env).values())
    opts = []
    for (score, (c, u, _v, n, half), phi, tilt) in cands[:6]:
        for sk in (1.0, -1.0):
            q = pilot.quat_for(-n, sk * u)
            gp = c + n * pilot.tip_reach
            d_h = max(prm.get("safe", 0.04), (pile_top + 0.012 - float(c[2])) / max(0.5, float(n[2])))
            hover = gp + n * d_h
            s_h = ik_near(env, pilot, hover, q, list(SEED_DOWN.values()))
            s_g = ik_near(env, pilot, gp, q, list(SEED_DOWN.values()))
            if s_h and s_g:
                opts.append((score[1], abs(phi), c, u, n, half, q, hover, s_h[0], phi, tilt))
                break
    if not opts:
        rec["fail"] = "no ring face IK"
        return rec
    for (_, _, c, _u, n, half, q, hover, q_hover, phi, tilt) in opts[:prm.get("rf_tries", 2)]:
        g_open = 2.0 * (half + OPEN_CLEAR) + prm.get("rf_open_extra", 0.002)
        gp = c + n * pilot.tip_reach
        start, q_s = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
        up = np.array([start[0], start[1], max(start[2], hover[2])])
        yield from go(pilot, start, up, q_s, q_s, 0.6, gap=g_open)
        yield from jtrap17(env, pilot, q_hover, gap=g_open)
        yield from pilot.reach(hover, q, g_open, timeout=0.8)
        t = {"phi": phi, "tilt": tilt, "half_mm": round(half * 1e3, 2)}
        ok, at = yield from guarded(pilot, hover, gp, q, g_open, prm.get("v_slow", 0.01), prm.get("f_guard", 3.0))
        t["down_ok"] = ok
        if not ok:
            rec["tries"].append(t)
            yield from go(pilot, at, at + n * 0.03, q, q, 0.8, gap=g_open)
            continue
        touched = yield from safe_close(pilot, gp, q, g_open, prm.get("rf_squeeze", 6.0), hold=0.2)
        pilot.bias = np.zeros(3)
        g = held_grip(env, pilot, "ring") if touched else [0.0, 0.0]
        t["touched"] = touched
        t["grip"] = [round(x, 2) for x in g]
        rec["tries"].append(t)
        if min(g) < 0.5:
            yield from back_open(pilot, gp, gp + n * 0.03, q, g_open)      # back off, then open
            continue
        F = prm.get("rf_squeeze", 6.0)
        p1 = gp + UP * prm.get("f_lift", 0.012)
        yield from go(pilot, gp, p1, q, q, 0.5, F=F)
        u_h = unit(horiz(quat_to_mat(q) @ pilot.closing_w))
        if tilt > 0.5:
            # turned back to fingers down only once lifted clear of the pile (hang_e)
            extra["untilt_q"], extra["untilt_deg"] = pilot.quat_for(-UP, u_h), tilt
        g = held_grip(env, pilot, "ring")
        rec["grip_after"] = [round(x, 2) for x in g]
        if min(g) < 0.3:
            rec["fail"] = "ring lost on the turn"
            return rec
        rp, rR = part_frame(env, "ring")
        Rw = quat_to_mat(pilot._wrist()[1])
        extra.update({"held_tok": "ring", "held_rel": Rw.T @ (rp - pilot.grasp_now()), "held_R": Rw.T @ rR,
                      "held_g_open": g_open, "held_q": np.asarray(pilot.last_q)})
        rec["held"] = True
        return rec
    rec["fail"] = "ring not held"
    return rec


def ring_route(env, pilot, extra, prm):
    """ring_face_pick, hang_e (the ring held), lay_e (key 1 at the back of the row: on top)."""
    rec = {}
    p2 = dict(prm, e_squeeze=prm.get("rf_squeeze", 6.0), e_carry_n=prm.get("rf_squeeze", 6.0),
              e_drag_flip=prm.get("e_drag_flip", True))
    r1 = yield from ring_face_pick(env, pilot, extra, p2)
    rec["pick"] = _short(r1, ("n_free", "tries", "grip_after", "held", "fail", "best"))
    if not r1.get("held"):
        rec["fail"] = r1.get("fail", "ring not held")
        if "held_tok" not in extra:
            # back off 30 mm.  This path did not run on seeds 0-2, so the port's identity runs do not cover it;
            # go is the same function the development code called here
            p, q = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
            yield from go(pilot, p, p + UP * 0.03, q, q, 0.6, gap=0.02)
        return rec
    r2 = yield from hang_e(env, pilot, extra, p2)
    rec["hang"] = _short(r2, ("order", "grip_min_lift", "held", "fail", "lowest_mm"))
    if "fail" in r2:
        rec["fail"] = r2["fail"]
        p, q = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
        for _k in range(int(0.3 / env.control_dt)):
            yield pilot.action(p, q, extra.get("held_g_open", 0.02) + 0.004)
        for kk in ("held_tok", "held_rel", "held_R", "held_g_open", "held_q"):
            extra.pop(kk, None)
        return rec
    r3 = yield from lay_e(env, pilot, extra, p2)
    rec["lay"] = _short(r3, ("order", "dir", "sgn", "behind", "hf_max", "warn", "fstop", "t_drag", "slow_steps",
                             "apart", "lay_hang_mm"))
    return rec


def pick_part_f(env, pilot, extra, prm, tok=None):
    """pick_part with the hand turned to the part's face (plan_pick_pf, tilt_frac of the way): the free option with
    the longest edge contact, its hover backed off along the hand's axis, both inside the joint limits; guarded
    descent along the hand's axis, re-aim 12 mm off it, pinch e_squeeze; off the pile f_lift and the hand turned
    back to fingers down about the pinch.  The part becomes the held part (held_* keys)."""
    tok = tok or prm["tok"]
    dt = env.control_dt
    if "q7_ref" not in extra:
        ref_wrist(env, pilot, extra)
    p_s, q_s = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
    for _k in range(int(prm.get("t_rest", 2.0) / dt)):
        if _others_still(env) < 0.003:
            break
        yield pilot.action(p_s, q_s, prm.get("open_to", 0.03))
    yaws = prm.get("e_yaws", (0.0, 10.0, -10.0, 20.0, -20.0))
    tf = prm.get("tilt_frac", 1.0)
    f_guard = prm.get("f_guard", 3.0)
    F = prm.get("e_squeeze", 3.0)
    rec = {"tok": tok, "tries": []}
    tried = set()

    def plans_now(sts=None, yw=None):
        nk, a, cen, half_len = part_frame_axis(env, tok)
        st = sts or [round(half_len - x, 4) for x in np.arange(prm.get("e_from_end", 0.006), half_len * 0.75, 0.002)]
        return plan_pick_pf(env, tok, dense(env, skip=(tok,)), st, yw or yaws, dz=prm.get("e_dz", 0.0005),
                            tilt_frac=tf, tilt_max=prm.get("tilt_max", 40.0))

    for _attempt in range(prm.get("pick_tries", 2)):
        pile_top = max(float(verts(p)[:, 2].max()) for p in parts(env).values())
        plans = plans_now()
        cands = sorted([b for b in plans if b[0][0] == 0 and -b[0][1] >= prm.get("e_grip_min", 0.004)],
                       key=lambda b: (b[0][1], -b[2]))
        opts = []
        for (score, (c, u, _v, n, half), xp, yaw, tilt) in cands[:prm.get("n_cands", 8)]:
            for sk in (1.0, -1.0):
                if (xp, yaw, sk) in tried:
                    continue
                q = pilot.quat_for(-n, sk * u)
                gp = c + n * pilot.tip_reach
                d_h = max(prm.get("safe", 0.04), (pile_top + 0.012 - float(c[2])) / max(0.5, float(n[2])))
                hover = gp + n * d_h
                s_h = ik_near(env, pilot, hover, q, list(SEED_DOWN.values()))
                s_g = ik_near(env, pilot, gp, q, list(SEED_DOWN.values()))
                if s_h and s_g:
                    q7 = float(s_g[0][6])
                    room = min(q7 + 2.897, 2.897 - q7)
                    opts.append((room < prm.get("q7_margin", 0.25), score[1], -room, xp, yaw, sk, q, c, u, n, half,
                                 hover, s_h[0], tilt))
        if not opts:
            rec["tries"].append({"n_opts": 0, "n_free": len(cands)})
            break
        opts.sort(key=lambda o: (o[0], o[1], o[2]))
        _, sc1, _, xp, yaw, sk, q, c, u, n, half, hover, q_hover, tilt = opts[0]
        tried.add((xp, yaw, sk))
        g_open = 2.0 * (half + OPEN_CLEAR)
        gp = c + n * pilot.tip_reach
        start, q_s = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
        up = np.array([start[0], start[1], max(start[2], hover[2])])
        yield from go(pilot, start, up, q_s, q_s, 0.6, gap=g_open)
        yield from jtrap17(env, pilot, q_hover, gap=g_open)
        yield from pilot.reach(hover, q, g_open, timeout=0.8)
        t = {"xp": xp, "yaw": yaw, "sk": sk, "tilt": tilt, "grip_mm": round(-sc1 * 1e3, 1)}
        ok, at = yield from guarded(pilot, hover, gp + n * 0.012, q, g_open, prm.get("v_fast", 0.03), f_guard)
        if ok:
            again = {(b[2], b[3]): b for b in plans_now((xp,), (yaw,))}
            if (xp, yaw) in again:
                (s2, (c2, u2, v2, n2, half2), _, _, _) = again[(xp, yaw)]
                t["re_hits"] = s2[0]
                if s2[0] == 0 and np.linalg.norm(c2 - c) < prm.get("reaim_max", 0.008):
                    c, half, n = c2, half2, n2
                    q = pilot.quat_for(-n2, sk * u2 if float(u2 @ u) >= 0 else -sk * u2)
                    gp = c + n * pilot.tip_reach
                    g_open = 2.0 * (half + OPEN_CLEAR)
                    st = yield from fstep(pilot, go(pilot, at, gp + n * 0.012, pilot.last_q, q, 0.5, gap=g_open),
                                          F_STOP, "re-aim", t)      # the re-aim stopped at F_STOP
                    if st is not None:
                        ok, at = False, np.asarray(pilot.last_p)
                    else:
                        ok, at = yield from guarded(pilot, gp + n * 0.012, gp, q, g_open, prm.get("v_slow", 0.008),
                                                    f_guard)
                else:
                    ok = False
            else:
                ok = False
        t.update({"ok": ok, "hf": round(hf(pilot), 2)})
        rec["tries"].append(t)
        if not ok:
            yield from go(pilot, pilot.last_p, np.asarray(pilot.last_p) + n * 0.02, pilot.last_q, pilot.last_q, 0.8,
                          gap=g_open)
            continue
        touched = yield from safe_close(pilot, gp, q, g_open, F, hold=0.15)
        p = gp + pilot.bias
        pilot.bias = np.zeros(3)
        g = held_grip(env, pilot, tok) if touched else [0.0, 0.0]
        rec["grip_ff"] = [round(x, 2) for x in g]
        if min(g) < 0.5:
            yield from back_open(pilot, p, p + n * 0.02, q, g_open)      # back off, then open
            continue
        p1 = p + UP * prm.get("f_lift", 0.012)
        yield from go(pilot, p, p1, q, q, 0.5, F=F)
        u_h = unit(horiz(quat_to_mat(q) @ pilot.closing_w))
        if tilt > 0.5:
            extra["untilt_q"], extra["untilt_deg"] = pilot.quat_for(-UP, u_h), tilt
        g = held_grip(env, pilot, tok)
        rec["grip_after"] = [round(x, 2) for x in g]
        if min(g) < 0.3:
            rec["fail"] = "part lost on the turn"
            return rec
        kp, R = part_frame(env, tok)
        Rw = quat_to_mat(pilot._wrist()[1])
        extra.update({"held_tok": tok, "held_rel": Rw.T @ (kp - pilot.grasp_now()), "held_R": Rw.T @ R,
                      "held_g_open": g_open, "held_q": np.asarray(pilot.last_q)})
        rec.update({"xp": xp, "yaw": yaw, "tilt": tilt, "held": True})
        return rec
    return rec


def grip_test(env, pilot, extra, prm):
    """After the pinch, before hold_s: the squeeze taken to carry_n over 0.4 s, key 1 lifted gt_h at gt_v (the
    chain begins to hang from it) and held gt_wait; key 1 must stay held (the weaker finger over gt_fmin) and still
    in the hand (under gt_mm and gt_deg from its pose after the squeeze).  On success hold_s goes on from there
    (pre_lift, grip_F_now); otherwise key 1 is put back down, let go, and the hand rises (the pinch keys dropped)."""
    dt = env.control_dt
    F0, F = extra.get("pick_F", 3.0), prm.get("carry_n", 8.0)
    p0, q0 = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    n = int(0.4 / dt)
    for k in range(n):
        yield pilot.action(p0, q0, servo_gap(pilot, F0 + (F - F0) * smooth((k + 1) / n)))
    ref = kih(env, pilot)
    h = prm.get("gt_h", 0.05)
    n = max(2, int(h / prm.get("gt_v", 0.025) / dt))
    gmin, dmax, amax = 99.0, 0.0, 0.0

    def measure():
        p_k, R_k = kih(env, pilot)
        d = float(np.linalg.norm(p_k - ref[0]))
        a = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(R_k @ ref[1].T)) - 1.0)))))
        return min(key1_grip(env)), d, a

    g_ref = key1_grip(env)          # the hold when the lift begins
    pc = log_pinch(env, "ramp", extra.get("pick_xp"), g_ref, F)
    if extra.get("_rp_left", 0) > 0 and min(g_ref) < prm.get("rp_fmin", 1.0):
        # the squeeze did not reach key 1; nothing lifted: the caller pinches again at the next station
        for kk in ("pick_p", "pick_q", "pick_F", "rel", "pick_xp", "pick_tilt", "pre_lift", "grip_F_now"):
            extra.pop(kk, None)
        return {"weak": True, "ok": False, "g_ref": [round(x, 2) for x in g_ref], "contacts": pc["contacts"]}
    sd = None
    for k in range(n):
        p_k = p0 + UP * h * smooth((k + 1) / n)
        yield pilot.action(p_k, q0, servo_gap(pilot, F))
        g, d, a = measure()
        gmin, dmax, amax = min(gmin, g), max(dmax, d), max(amax, a)
        g2 = key1_grip(env)
        if _sd_on(prm, "grip_test") and hold_weak(g2, g_ref, prm):
            sd = yield from set_down(env, pilot, p_k, q0, p0 + UP * 0.002, F, g2, prm, why="grip_test lift",
                                     g_ref=g_ref)
            break
    if sd is None:
        for _k in range(int(prm.get("gt_wait", 0.4) / dt)):
            yield pilot.action(p0 + UP * h, q0, servo_gap(pilot, F))
            g, d, a = measure()
            gmin, dmax, amax = min(gmin, g), max(dmax, d), max(amax, a)
            g2 = key1_grip(env)
            if _sd_on(prm, "grip_test") and hold_weak(g2, g_ref, prm):
                sd = yield from set_down(env, pilot, p0 + UP * h, q0, p0 + UP * 0.002, F, g2, prm,
                                         why="grip_test wait", g_ref=g_ref)
                break
    rec = {"grip_min": round(gmin, 2), "moved_mm": round(dmax * 1e3, 1), "turned_deg": round(amax, 1),
           "g_ref": [round(x, 2) for x in g_ref]}
    if sd is not None:        # set down and let go already; the pinch keys dropped as below
        rec.update({"ok": False, "set_down": sd})
        for kk in ("pick_p", "pick_q", "pick_F", "rel", "pick_xp", "pick_tilt", "pre_lift", "grip_F_now"):
            extra.pop(kk, None)
        return rec
    ok = gmin > prm.get("gt_fmin", 1.0) and dmax < prm.get("gt_mm", 4.0) * 1e-3 and amax < prm.get("gt_deg", 15.0)
    rec["ok"] = bool(ok)
    if ok:
        extra["pre_lift"] = extra.get("pre_lift", 0.0) + h
        extra["grip_F_now"] = F
        return rec
    # back down where it was, let go, rise (as put_down, lower63: stopped at put_f, slowed near the table)
    st = yield from lower63(env, pilot, p0 + UP * h, p0 + UP * 0.002, q0, lambda: servo_gap(pilot, F), 0.03,
                            prm.get("put_f", 3.0), prm, "grip_test down")
    p_d = np.asarray(pilot.last_p, float)
    rec["down_stop"] = st
    g_open = max(0.012, pilot.gap_now() + 0.006)
    m = int(0.3 / dt)
    g1 = pilot.gap_now()
    for k in range(m):
        yield pilot.action(p_d, q0, g1 + (g_open - g1) * smooth((k + 1) / m))
    yield from go(pilot, p_d, p_d + UP * 0.04, q0, q0, 0.8, gap=g_open)
    for kk in ("pick_p", "pick_q", "pick_F", "rel", "pick_xp", "pick_tilt", "pre_lift", "grip_F_now"):
        extra.pop(kk, None)
    return rec


def key1_grip_pts(env):
    """Per finger (left, right): the contact force between it and key 1 (pads and frames, N) and the force-weighted
    mean of those contacts' points (world; None when no contact)."""
    key1_grip(env)
    k1, lf, rf = env._c03_grip_ids
    c = env.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
    ga, gb = np1(c["geom_a"]).ravel().astype(int), np1(c["geom_b"]).ravel().astype(int)
    f = np.linalg.norm(np1(c["force"]).reshape(-1, 3), axis=1)
    pos = np1(c["position"]).reshape(-1, 3)
    F, P = [0.0, 0.0], [np.zeros(3), np.zeros(3)]
    for i in range(len(ga)):
        a, b = int(ga[i]), int(gb[i])
        other = b if a in k1 else (a if b in k1 else None)
        if other is None:
            continue
        j = 0 if other in lf else (1 if other in rf else None)
        if j is not None:
            F[j] += float(f[i])
            P[j] = P[j] + float(f[i]) * pos[i]
    return F, [P[j] / F[j] if F[j] > 1e-9 else None for j in (0, 1)]


def pinch_point_k(env):
    """The pinch on key 1 in key 1's frame: the midpoint of the two fingers' mean contact points (invariant when key 1
    turns about the closing axis, as it does when it is lifted and hangs), or None unless both fingers touch it."""
    F, P = key1_grip_pts(env)
    if P[0] is None or P[1] is None:
        return None
    kp, R = key1_pose(env)
    return R.T @ (0.5 * (P[0] + P[1]) - kp)


def mark_pinch(env, pilot, extra):
    """Record the pinch right after a pick held: where it sits on key 1 (pinch_point_k) and the pads' gap, the
    reference pinch_now compares against."""
    pk = pinch_point_k(env)
    if pk is not None:
        extra["pinch_k"] = pk
    extra["pinch_gap"] = float(pilot.gap_now())


def pinch_now(env, pilot, extra, prm):
    """Key 1 in the pinch now: the contact force between key 1 and each finger (pads and frames), the pads' own force,
    key 1's lowest point above the table, the pads' gap against the pinch's (pinch_gap, else gap0_mm), where the pinch
    sits on key 1 against the pinch's (pinch_k; before mark_pinch: rel, the planned pinch, in its x-y), the closing axis
    across key 1's blade.  ok when all hold: min grip > grip_n (1 N), low > low_mm (90 mm), drift < drift_mm (3 mm),
    |gap - pinch gap| < gap_tol_mm (1 mm), |cos(closing axis, key 1's long axis)| < ax_max (0.45: the pinch across its
    edges or its faces).
    With hold_clear (default hang_clear, 10 mm: the low hand-off), "lifted" is what hangs from key 1 clearing what lies
    under it by lift_min (5 mm; chain_low, clear_mm) instead of key 1's lowest point over low_mm."""
    kp, R = key1_pose(env)
    pad_l, pad_r = (np.asarray(x, float) for x in pilot._pads())
    u = unit(pad_r - pad_l)
    F, P = key1_grip_pts(env)
    pk = pinch_point_k(env)
    low = (float(verts(env.keychain["key1"])[:, 2].min()) - TABLE_Z) * 1e3
    gap = pilot.gap_now() * 1e3
    out = {"grip": [round(x, 2) for x in F], "pads": [round(x, 2) for x in pilot.pad_forces()],
           "low_mm": round(low, 1), "gap_mm": round(gap, 2),
           "pk_mm": None if pk is None else (pk * 1e3).round(1).tolist(), "ax": round(abs(float(R[:, 0] @ u)), 3),
           "kind": "edges" if abs(float(R[:, 1] @ u)) >= abs(float(R[:, 2] @ u)) else "faces"}
    why = []
    if min(F) <= prm.get("grip_n", 1.0):
        why.append("grip")
    if prm.get("hold_clear", prm.get("hang_clear", 0.010)):        # the low hand-off
        out["clear_mm"] = round(chain_low(env, "key1", _fixed_boxes(env)) * 1e3, 1)
        if out["clear_mm"] < prm.get("lift_min", 0.005) * 1e3:
            why.append("not lifted")
    elif low <= prm.get("low_mm", 90.0):
        why.append("not lifted")
    if out["ax"] > prm.get("ax_max", 0.45):        # the closing axis across key 1 (its edges or its faces)
        why.append("closing axis")
    d = float("nan")
    if pk is not None and extra.get("pinch_k") is not None:
        d = float(np.linalg.norm(pk - np.asarray(extra["pinch_k"]))) * 1e3
        out["ref"] = "pinch_k"
    elif pk is not None and extra.get("rel") is not None:
        d = float(np.linalg.norm(pk[:2] - np.asarray(extra["rel"], float)[:2])) * 1e3
        out["ref"] = "rel"
    out["drift_mm"] = round(d, 1)
    if not d < prm.get("drift_mm", 3.0):
        why.append("drift")
    if pk is not None:
        # key 1's blade where it is pinched: its width across (key y) within 2 mm of the pinch along it, and how far
        # the pinch is from the tip end (key 1's +x end)
        own = (np.concatenate(G._hulls(env.keychain["key1"])) - kp) @ R
        near = np.abs(own[:, 0] - pk[0]) <= 0.002
        out["w_mm"] = round(float(np.ptp(own[near, 1])) * 1e3, 2) if near.sum() >= 2 else None
        out["to_tip_mm"] = round(float(own[:, 0].max() - pk[0]) * 1e3, 1)
    g0 = extra.get("pinch_gap")
    g0 = g0 * 1e3 if g0 is not None else prm.get("gap0_mm")
    if g0 is not None:
        out["gap0_mm"] = round(float(g0), 2)
        if abs(gap - float(g0)) >= prm.get("gap_tol_mm", 1.0):
            why.append("gap")
    out["ok"] = not why
    if why:
        out["why"] = why
    return out


def put_down(env, pilot, extra, prm):
    """Key 1 (held, lifted or not) lowered back to put_z (12 mm) above the height it was pinched at (pick_p) at put_v
    (0.04 m/s), stopping where the hand bears put_f (3 N); let go, the hand up 6 cm; the pinch keys dropped."""
    dt = env.control_dt
    p_now, q_now = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    pp = extra.get("pick_p")
    z_to = (float(np.asarray(pp)[2]) if pp is not None else p_now[2] - 0.11) + prm.get("put_z", 0.012)
    tgt = np.array([p_now[0], p_now[1], min(p_now[2], z_to)])
    g = servo_gap(pilot, extra.get("carry_n", prm.get("carry_n", 8.0)))
    stop = yield from lower63(env, pilot, p_now, tgt, q_now, lambda: g, prm.get("put_v", 0.04), prm.get("put_f", 3.0),
                              prm, "put_down")
    at = np.asarray(pilot.last_p, float)
    g1 = float(pilot.gap_now())
    g_open = max(0.012, g1 + 0.006)
    m = int(0.3 / dt)
    for k in range(m):
        yield pilot.action(at, q_now, g1 + (g_open - g1) * smooth((k + 1) / m))
    up = at + UP * 0.06
    n2 = max(2, int(0.06 / 0.04 / dt))
    for k in range(n2):
        yield pilot.action(at + (up - at) * smooth((k + 1) / n2), q_now, g_open)
    for kk in ("pick_p", "pick_q", "pick_F", "rel", "pick_xp", "pick_tilt", "pre_lift", "grip_F_now", "lifted", "p_up",
               "q_up", "carry_n", "pinch_k", "pinch_gap"):
        extra.pop(kk, None)
    return {"down_to_mm": round(float(at[2]) * 1e3, 1), "hf_stop": stop}


def _qang(a, b):
    """The angle (rad) between two unit quaternions."""
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(np.asarray(a, float), np.asarray(b, float))))))


def pacer(env, pilot, gen, prm):
    """The stage gen's commands paced.  An action whose grasp target (pilot.last_p) moves more than pace_v x dt (pace_v
    0.08 m/s) or whose hand orientation (last_q) turns more than pace_w x dt (25 deg/s) from the last command sent is
    preceded by commands along the way (the point and the fingers' command linearly, the orientation by turn_safe), as
    many as keep both rates.  A hand force over pace_f (3 N) and 1 N over its value when they began ends them early; the
    action itself is then not sent and the stage goes on from where the hand is (pilot.last_p: the last command sent).
    The paths are the stages' own; they take longer where they asked for more.  Unpaced, a 140 mm rise in 0.8 s left the
    grasp point 46 mm off its command and 37 mm past it once the command stopped (seed 0); ring_route's joint paths ran
    up to 44 mm behind (seed 1); the ring pinch's first leg turned the hand at the controller's joint-step cap (seeds 0
    and 7: 24 mm off 1.05 s in)."""
    dt = env.control_dt
    v_max = prm.get("pace_v", 0.08) * dt
    w_max = math.radians(prm.get("pace_w", 25.0)) * dt
    f_max = prm.get("pace_f", 3.0)
    lp = getattr(pilot, "last_p", None)
    p_prev = np.asarray(pilot.grasp_now() if lp is None else lp, float).copy()
    q_prev = np.asarray(pilot.last_q, float).copy()
    f_prev = None       # the fingers' command last sent
    while True:
        try:
            a = next(gen)
        except StopIteration as e:
            return e.value
        p, q = np.asarray(pilot.last_p, float).copy(), np.asarray(pilot.last_q, float).copy()
        k = max(1, int(math.ceil(float(np.linalg.norm(p - p_prev)) / v_max - 1e-6)),
                int(math.ceil(_qang(q, q_prev) / w_max - 1e-6)))
        cut = False
        if k > 1:
            f0 = float(np.linalg.norm(pilot.hand_force()))
            fing = a[7:].clone()
            f_from = fing if f_prev is None else f_prev
            for i in range(1, k):
                s = i / k
                b = pilot.action(p_prev + (p - p_prev) * s, turn_safe(q_prev, q, s), 0.0)
                b[7:] = f_from + (fing - f_from) * s
                f_prev = b[7:].clone()
                yield b
                f = float(np.linalg.norm(pilot.hand_force()))
                if f > f_max and f > f0 + 1.0:
                    cut = True
                    break
        if cut:
            p_prev = np.asarray(pilot.last_p, float).copy()
            q_prev = np.asarray(pilot.last_q, float).copy()
            continue
        pilot.last_p, pilot.last_q = p, q       # the stage's own command, as its action was built
        f_prev = a[7:].clone()
        yield a
        p_prev, q_prev = p, q


def guard61(env, pilot, gen, held=False, prm=None):
    """guard15 with its force checks reading the force inside the step: the wrist's largest 10 ms mean over the step's
    physics steps (wrist_in_step) against guard_n, as well as the env's peak against max(guard_n, its value at the
    stage's start), and the arm links' largest 10 ms mean over the step (arm_in_step) as well as their value at its end
    (arm_now).  The stage's commands are paced first (pacer; pace, default on) and, with pathguard, watched by the
    lost-path guard (guard).  Everything else as guard15: gen's actions (a stage), stopped when the force passes guard_n
    or, with held, when key 1 is no longer held; then the hand holds where it is measured and rises 30 mm in 1.5 s.
    Returns (the stage's result, None) or (None, why)."""
    prm = prm or {}
    if prm.get("pace", True):       # the stage's commands paced (innermost)
        gen = pacer(env, pilot, gen, prm)
    if prm.get("pathguard"):        # the lost-path guard, as the back half's
        gen = guard(env, pilot, gen, prm)
    guard_n = prm.get("guard_n", 30.0)
    base = float(np1(env._peak_force)[0])
    ref = kih(env, pilot) if held else None
    pilot._c03_release = False
    low, why = 0, None
    check, L, k_l = prm.get("goal_check", True), None, 0
    while why is None:
        try:
            a = next(gen)
        except StopIteration as e:
            return e.value, None
        except Exception as e:
            if not isinstance(e, PlanFail):
                raise
            why = f"plan: {e}"
            break
        if check:
            if L is None or k_l % 10 == 0:
                L = local_pts(env, pilot)
            k_l += 1
            p_c = np.asarray(pilot.last_p, float) + pilot.bias
            c = check16(env, [(p_c, np.asarray(pilot.last_q, float))], L, prm.get("goal_table", -0.0003),
                        prm.get("goal_door", -0.0005))
            if not c["ok"]:
                why = f"goal not clear ({c['z_min_mm']} mm over the table, {c['door_hits']} points in the door)"
                break
        yield a
        peak = float(np1(env._peak_force)[0])
        f_in = wrist_in_step(env)
        arm_f, arm_link = arm_now(env)
        arm_in = arm_in_step(env)
        if f_in > guard_n:
            why = f"wrist 10 ms force {f_in:.1f} N"
        elif peak > max(guard_n, base):
            why = f"wrist 10 ms force {peak:.1f} N"
        elif max(arm_f, arm_in) > guard_n:
            why = f"arm link {arm_link} 10 ms force {max(arm_f, arm_in):.1f} N"
        elif held and not getattr(pilot, "_c03_release", False):
            low = low + 1 if min(key1_grip(env)) < prm.get("pad_min", 0.2) else 0
            p_k, R_k = kih(env, pilot)
            d = float(np.linalg.norm(p_k - ref[0]))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(R_k @ ref[1].T)) - 1.0)))))
            if low >= prm.get("lost_n", 5):
                why = "key 1 not held (finger forces)"
            elif d > prm.get("lost_mm", 6.0) * 1e-3 or ang > prm.get("lost_deg", 25.0):
                why = f"key 1 moved in the hand ({d * 1e3:.1f} mm, {ang:.0f} deg)"
    gen.close()
    g, q, gap = pilot.grasp_now(), np.asarray(pilot._wrist()[1], float), pilot.gap_now()
    pilot.bias = np.zeros(3)
    pilot.trim = np.zeros(3)
    n = int(1.5 / env.control_dt)
    for k in range(n):
        yield pilot.action(g + UP * 0.03 * smooth((k + 1) / n), q, gap)
    return None, why


def ring64(env, pilot, extra, prm):
    """The ring pinched by its rim and lifted off its hook, the first leg (home to over the ring) slowed and turned
    along the way.  The rim orientation commanded at once (pilot.move) turned the hand at the controller's joint-step
    cap: the grasp point ran 23-24 mm off its command 1.05 s in (seeds 0 and 7; 284-351 mm at most).  Here the leg's
    grasp point and orientation follow one smoothstep (turn_toward) over max(t_hover, r64_k x turn / r64_w, r64_k x
    distance / r64_v) (r64_k 1.5: the smoothstep's peak rate; r64_w 25 deg/s, r64_v 0.08 m/s), lengthened r64_grow
    (1.3x) while the controller's IK model (CtrlIK) steps a joint more than r64_dq (0.04 rad) in a control step (at most
    5 times).  Then the reach, the descent, the rim pinch and the lift off the hook."""
    dt = env.control_dt
    rp, rR = (np1(x) for x in env.ring_pose())
    bp, bR = np1(env.board.entity.get_pos()), quat_to_mat(np1(env.board.entity.get_quat()))
    out = unit(bR[:, 0] - UP * float(bR[:, 0] @ UP))
    c_ax = unit(np.cross(UP, out))
    c_home = quat_to_mat(pilot.origin_q) @ pilot.closing_w
    q_rim = pilot.quat_for(-UP, c_ax if float(c_home @ c_ax) >= 0 else -c_ax)
    g = rp + UP * RIM_ABOVE
    start = pilot.grasp_now()
    q_a = np.asarray(pilot._wrist()[1], float)
    p_b = g + UP * HOVER
    turn = math.degrees(_qang(q_a, q_rim))
    dist = float(np.linalg.norm(p_b - start))
    k_pk = prm.get("r64_k", 1.5)
    T = max(prm.get("t_hover", 1.5), k_pk * turn / prm.get("r64_w", 25.0), k_pk * dist / prm.get("r64_v", 0.08))
    ik = ctrl_ik(env)
    tries = []
    for i in range(6):
        n = max(2, int(math.ceil(T / dt)))
        poses = [(start + (p_b - start) * smooth((k + 1) / n), turn_toward(q_a, q_rim, smooth((k + 1) / n)))
                 for k in range(n)]
        _, qs, lags = ik.run(pilot, ik.start(), [(pp, quat_to_mat(qq)) for pp, qq in poses])
        dq = float(np.abs(np.diff(np.asarray([q_arm(env)] + list(qs), float), axis=0)).max())
        tries.append({"T": round(T, 2), "dq": round(dq, 4), "ik_lag_mm": round(max(lags) * 1e3, 1)})
        if dq <= prm.get("r64_dq", 0.04) or i == 5:
            break
        T *= prm.get("r64_grow", 1.3)
    for pp, qq in poses:
        yield pilot.action(pp, qq, RIM_GAP)
    yield from pilot.reach(p_b, q_rim, RIM_GAP)
    yield from pilot.reach(p_b, q_rim, RIM_GAP, timeout=prm.get("t_reach", 0.8))
    yield from pilot.move(p_b, g, q_rim, RIM_GAP, prm.get("t_rim_down", 1.2))
    yield from pilot.close(g, q_rim, RIM_GAP, squeeze=RIM_SQUEEZE)
    g_rim = pilot.grip_gap
    rb = bR.T @ (rp - bp)
    pts = [rb[[0, 2]], np.array([rb[0], LIFT_Z])] + [np.array(p) for p in LIFT_PATH if p[0] > rb[0]]
    p_now = g
    rate = prm.get("lift_rate", LIFT_RATE)
    for a, b in zip(pts[:-1], pts[1:], strict=False):
        n = max(2, int(np.linalg.norm(b - a) / rate / dt))
        for k in range(n):
            s = smooth((k + 1) / n)
            x, z = a + (b - a) * s
            p_now = bp + bR @ np.array([x, rb[1], z]) + UP * RIM_ABOVE
            yield pilot.action(p_now, q_rim, g_rim)
    extra.update({"q_rim": q_rim, "g_rim": g_rim, "p_now": p_now})
    return {"g_rim_mm": round(g_rim * 1e3, 2), "q7": round(wrist_joint(env)[0], 2),
            "ring_low_mm": round((float(verts(env.ring)[:, 2].min()) - TABLE_Z) * 1e3, 1),
            "leg_T": round(len(poses) * dt, 2), "turn_deg": round(turn, 1)}


def ringlay(env, pilot, gen, prm=None):
    """lay14's actions passed on unchanged, the ring read after each: its tilt (its axis from vertical: 0 deg flat, 90
    deg on edge) and its spin.  From the first action that opens the fingers (a finger's command over the first action's
    by 0.25 mm) to the stage's end: the tilt there (tilt_rel) and at the end (tilt_end), the ring's largest spin after
    it and when, the parts on the ring then and at the end; tip: the tilt fell by more than tip_deg (45 deg).  lay14's
    record gains "ringlay"."""
    rg = env.ring.entity

    def tilt():
        R = np.asarray(env.ring_pose()[1].detach().cpu()).reshape(-1, 3, 3)[0]
        return math.degrees(math.acos(min(1.0, abs(float(R[2, 2])))))

    h0, rel, w_max, t_w = None, None, 0.0, None
    res = None
    try:
        while True:
            try:
                a = next(gen)
            except StopIteration as e:
                res = e.value
                break
            h = float(abs(a[7:]).max())
            if h0 is None:
                h0 = h
            if rel is None and h > h0 + 2.5e-4:
                rel = {"t_rel": _t(env), "tilt_rel": round(tilt(), 1), "on_rel": on_ring(env)}
            yield a
            if rel is not None:
                w = float(np.linalg.norm(np1(rg.get_dofs_velocity()).reshape(-1)[3:6]))
                if w > w_max:
                    w_max, t_w = w, _t(env)
    finally:
        gen.close()
    if rel is not None:
        t1 = tilt()
        rel.update({"tilt_end": round(t1, 1), "w_max": round(w_max, 1), "t_wmax": t_w, "on_end": on_ring(env),
                    "tip": bool(rel["tilt_rel"] - t1 > (prm or {}).get("tip_deg", 45.0))})
    else:
        rel = {"t_rel": None}
    if isinstance(res, dict):
        res["ringlay"] = rel
    return res


def _yaw_q(q, th):
    """The wrist quaternion q turned th (rad) about the vertical."""
    return mat_to_quat(axis_angle(UP, th) @ quat_to_mat(np.asarray(q, float)))


def _leg(p0, p1, q0, q1, T, dt, th=None):
    """One smoothstep leg as (grasp point, quaternion) per control step, as fast_to (n = int(T / dt)); with th, the
    orientation q0 turned th about the vertical along the way instead (q1 unused)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(T / dt))
    out = []
    for k in range(n):
        s = smooth((k + 1) / n)
        out.append((p0 + (p1 - p0) * s, _yaw_q(q0, th * s) if th is not None else turn_safe(q0, q1, s)))
    return out


def lay_ik(env, pilot, legs):
    """The controller's IK model (CtrlIK) stepped along legs ([(grasp point, quaternion)], one per control step) from
    the measured joints: the joints' least margin to their limits (rad; Q_LO, Q_HI), its joint (1-7) and step, the
    largest IK lag (mm) and joint 7 at the end."""
    ik = ctrl_ik(env)
    _, qs, lags = ik.run(pilot, ik.start(), [(g, quat_to_mat(q)) for g, q in legs])
    Q = np.asarray(qs, float)
    M = np.minimum(Q - Q_LO, Q_HI - Q)
    k, j = np.unravel_index(int(M.argmin()), M.shape)
    return {"marg": round(float(M.min()), 3), "mj": int(j) + 1, "k": int(k), "n": len(legs),
            "lag_mm": round(float(max(lags)) * 1e3, 1), "q7_end": round(float(Q[-1, 6]), 2)}


def lay64(env, pilot, extra, prm):
    """The keychain laid (lay14) with its legs' times from their lengths: the lift to carry_z over max(1.0 s, l64_k x
    its height / l64_v), lay14's carry over max(t_carry, l64_k x its length / l64_v) and its descent over max(t_down,
    l64_k x its depth / l64_v) (l64_k 1.5: the smoothstep's peak; l64_v 0.08 m/s); at 1.0 s, 1.8 s and 1.5 s whatever
    their length, the grasp point ran up to 47-58 mm behind its command.  lay14's 50 mm rise after letting go stays
    0.6 s.  The let-go is watched (ringlay).
    Before the lift, the lay's legs (the lift, lay14's carry, descent and drag, as they will be commanded) are stepped
    through the controller's IK model (lay_ik).  When the joints' least margin is under lay_marg (0.05 rad), the same
    legs are tried with the hand turned half a turn about the vertical at the carry height (either way; the rim pinch is
    symmetric: the ring and what hangs from it turn with the hand, so the row's order along the closing axis is kept and
    the drag runs the other way in the world, from the other side of the end spot), over max(2 s, l64_k x 180 deg /
    l64_w (25 deg/s)); the better of them is flown when it has the larger margin.  Unturned, the lay lost its path in
    the descent on seeds 3, 4, 5 and 8, a joint at its limit: every seed whose rim pinch left joint 7 at about
    -1.9 rad."""
    dt = env.control_dt

    def plan(c_ax, plus):
        if prm.get("drag_flip"):
            plus = not plus
        d = c_ax if plus else -c_ax
        f0, n, t = rail(env)
        L = prm.get("drag_len", 0.04)
        end = f0 + n * prm.get("end_spot", 0.09) + t * prm.get("end_t", -0.04)
        if prm.get("end_xy") is not None:
            end = np.array([float(prm["end_xy"][0]), float(prm["end_xy"][1]), float(f0[2])])
        start = end - d * L
        r0, rn, rt = rail(env)
        p2 = dict(prm, mode="drag", drag_dir="+c" if plus else "-c", drag_len=L,
                  d_spot=float((start - r0) @ rn), off_t=float((start - r0) @ rt))
        return p2, r0 + rn * p2["d_spot"] + rt * p2["off_t"], d          # lay14's patch, as it computes it

    def legs(q, p_now, c_ax, plus, th=None):
        """the lift, (th: the half turn,) lay14's carry, descent and drag with the hand at q (turned by th)."""
        p2_, target_, d_ = plan(c_ax, plus)
        z_up = max(p_now[2], z_c)
        p_up = np.array([p_now[0], p_now[1], z_up])
        out = _leg(p_now, p_up, q, q, max(1.0, k_pk * (z_c - p_now[2]) / v), dt) if p_now[2] < z_c else []
        q1 = q
        if th is not None:
            out += _leg(p_up, p_up, q, None, t_turn, dt, th=th)
            q1 = _yaw_q(q, th)
        low_ = min(float(verts(pp)[:, 2].min()) for pp in parts(env).values()) + (z_up - p_now[2])
        over = np.array([target_[0], target_[1], z_up])
        L_c = float(np.linalg.norm((target_ - p_up)[:2]))
        depth_ = max(0.0, low_ - TABLE_Z - 0.002)
        down = over - UP * depth_
        out += _leg(p_up, over, q1, q1, max(prm.get("t_carry", 1.8), k_pk * L_c / v), dt)
        out += _leg(over, down, q1, q1, max(prm.get("t_down", 1.5), k_pk * depth_ / v), dt)
        L, dz = prm.get("drag_len", 0.04), prm.get("drag_dz", 0.02)
        out += _leg(down, down + d_ * L - UP * dz, q1, q1, prm.get("t_drag", 2.5), dt)
        return out

    q = np.asarray(extra["q_rim"])
    c_ax = unit(horiz(quat_to_mat(q) @ pilot.closing_w))
    order, i1 = row_rank(env, c_ax)
    plus = i1 <= (len(order) - 1) / 2
    p_now = np.asarray(pilot.last_p, float)
    z_c = prm.get("carry_z", 0.0)
    k_pk, v = prm.get("l64_k", 1.5), prm.get("l64_v", 0.08)
    t_turn = max(2.0, k_pk * 180.0 / prm.get("l64_w", 25.0))
    rec64 = {}
    flip = None
    if prm.get("lay_ik", True):
        ia = lay_ik(env, pilot, legs(q, p_now, c_ax, plus))
        lk = {"t": _t(env), "q7": round(float(q_arm(env)[6]), 2), "as_is": ia}
        if ia["marg"] < prm.get("lay_marg", 0.05):
            tries = {}
            for th in (math.pi, -math.pi):
                tries[th] = lay_ik(env, pilot, legs(q, p_now, -c_ax, plus, th=th))
            th_b = max(tries, key=lambda k: tries[k]["marg"])
            lk["turned"] = {("+180" if k > 0 else "-180"): r for k, r in tries.items()}
            if tries[th_b]["marg"] > ia["marg"]:
                flip = th_b
        lk["flip_deg"] = None if flip is None else round(math.degrees(flip))
        rec64["layik"] = lk
    if p_now[2] < z_c:
        t_up = max(1.0, k_pk * (z_c - p_now[2]) / v)
        rec64["t_up"] = round(t_up, 2)
        yield from fast_to(pilot, p_now, np.array([p_now[0], p_now[1], z_c]), q, q, float(extra["g_rim"]), t_up,
                           env.control_dt)
        p_now = np.array([p_now[0], p_now[1], z_c])
    if flip is not None:
        for pp, qq in _leg(p_now, p_now, q, None, t_turn, dt, th=flip):
            yield pilot.action(pp, qq, float(extra["g_rim"]))
        q = _yaw_q(q, flip)
        extra["q_rim"] = q
        c_ax = unit(horiz(quat_to_mat(q) @ pilot.closing_w))
        order, i1 = row_rank(env, c_ax)
        plus = i1 <= (len(order) - 1) / 2
        rec64["t_turn"] = round(t_turn, 2)
    p2, target, d = plan(c_ax, plus)
    r0, rn, rt = rail(env)
    L_c = float(np.linalg.norm((target - p_now)[:2]))
    low = min(float(verts(pp)[:, 2].min()) for pp in parts(env).values())
    depth = max(0.0, low - TABLE_Z - 0.002)
    p2["t_carry"] = max(prm.get("t_carry", 1.8), k_pk * L_c / v)
    p2["t_down"] = max(prm.get("t_down", 1.5), k_pk * depth / v)
    rec64.update({"carry_mm": round(L_c * 1e3, 1), "t_carry": round(p2["t_carry"], 2),
                  "depth_mm": round(depth * 1e3, 1), "t_down": round(p2["t_down"], 2)})
    rec = yield from ringlay(env, pilot, lay14(env, pilot, extra, p2), prm)
    rec["dir"] = p2["drag_dir"]
    rec["lay64"] = rec64
    return rec


# ── key 1's pinch and route ──────────────────────────────────────────────────────────────────────────────────────


PAD_MIN_N = 0.02        # N: an elastomer pad under this on key 1 is not in contact (refuse_check)


def k1_pads(pc):
    """(left, right): the elastomer pads' forces on key 1 (N) in a pinch record (log_pinch's)."""
    out = []
    for side in ("left_elastomer", "right_elastomer"):
        out.append(sum(f for a, b, f in pc["contacts"] if "key1" in (a, b) and (side in a or side in b)))
    return out


def refuse_check(pc, r, i, prm):
    """A vertical pick's refusal test on its pinch record pc (log_pinch's, after the close): either elastomer pad's
    force on key 1 under pad_min_n (PAD_MIN_N) -> the refusal's record, else None.  A vertical pinch on one pad does not
    hold key 1: in development none of 8 held (7 lost key 1, 1 let it go), while the face picks (pick_f, pick_any_f; not
    tested here) carry key 1 on the finger frames across its width and held 3 of 4 hangs.  Every refused pad read 0.00 N
    (the other pad 0.43-1.12 N); the weakest pads that held read 0.07 and 0.14 N, so 0.02 N sits clear of both."""
    pads = k1_pads(pc)
    f_min = prm.get("pad_min_n", PAD_MIN_N)
    if min(pads) >= f_min:
        return None
    ref = {"i": i, "t": pc["t"], "xp": r.get("xp"), "yaw": r.get("yaw"), "set": r.get("set"),
           "pads": [round(x, 2) for x in pads], "why": f"a pad under {f_min:.2f} N"}
    return ref


def pinch_k1(env, pilot, extra, prm, i, rec, fv):
    """k1_loop's pinch (pick14s; pick_f when only face pinches are free) and its grip test, with the re-pinch: when the
    grip test finds key 1's share on the weaker finger under rp_fmin after the squeeze ramp (nothing lifted yet), key 1
    is let go there (rp_release) and pinched again at the next station (those tried left out), at most rp_max times
    (vertical pinches only).  A vertical pick is refused right after its close (refuse_check on its pinch record): let
    go there (rp_release), returned not held with r["refused"] its record.  Sets rec["pick"]; returns (the pick's
    result, the grip test or None)."""
    excl, reps = [], []
    while True:
        r = yield from (pick14s_ex(env, pilot, extra, prm, excl) if fv else pick_f(env, pilot, extra, prm))
        rec["pick"] = dict(_short(r, ("xp", "yaw", "sk", "tilt", "grip_ff", "gap_mm", "set", "held")),
                           how="v" if fv else "f", t=_t(env))
        if reps:
            rec["pick"]["repinch"] = reps
        if not r.get("held"):
            return r, None
        pc = log_pinch(env, "pick", r.get("xp"), key1_grip(env))
        if fv:      # the pad rule
            ref = refuse_check(pc, r, i, prm)
            if ref is not None:
                yield from rp_release(env, pilot)
                rec["pick"]["held"] = False
                rec["pick"]["refused"] = ref
                return dict(r, held=False, refused=ref), None
        ok_rp = fv and prm.get("repinch", True) and r.get("xp") is not None
        extra["_rp_left"] = (prm.get("rp_max", 2) - len(reps)) if ok_rp else 0
        gt = yield from grip_test(env, pilot, extra, prm)
        extra.pop("_rp_left", None)
        if gt.get("weak"):
            rp = {"i": i, "n": len(reps) + 1, "xp": r.get("xp"), "yaw": r.get("yaw"), "set": r.get("set"),
                  "g_ref": gt["g_ref"], "t": _t(env)}
            reps.append(rp)
            yield from rp_release(env, pilot)
            excl.append(r.get("xp"))
            continue
        rec["pick"]["test"] = gt
        return r, gt


def k1_route(env, pilot, extra, prm):
    """Key 1 picked at any free station (pick_any, or pick_any_f with the hand turned to its face when only those are
    free), the chain hung from it (hang_e), laid behind it with key 1 put down ahead (lay_k1).  A vertical pick is
    refused right after its close (refuse_check): let go there (rp_release), the held marks cleared, rec["refused"] its
    record and rec["fail"] set."""
    rec = {}
    pa = dict(prm, free_stations=prm.get("any_stations", ANY_STATIONS))
    how = prm.get("k1_how") or ("v" if k1_free(env, pa) else ("f" if k1_free_f(env, pa) else None))
    rec["how"] = how
    if how is None:
        rec["fail"] = "key 1 not free at any station"
        return rec
    excl, reps = [], []
    while True:         # the re-pinch (at most rp_max) when the squeeze ramp left key 1's share under rp_fmin
        pa2 = prm if not excl else dict(prm, any_stations=tuple(
            x for x in prm.get("any_stations", ANY_STATIONS) if all(abs(x - e) > 1e-4 for e in excl)))
        r1 = yield from (pick_any(env, pilot, extra, pa2) if how == "v" else pick_any_f(env, pilot, extra, pa2))
        rec["pick"] = {k: r1.get(k) for k in ("xp", "yaw", "tilt", "grip_ff", "held", "fail") if k in r1}
        if reps:
            rec["pick"]["repinch"] = reps
        if "fail" in r1:
            rec["fail"] = r1["fail"]
            return rec
        pc = log_pinch(env, "pick", r1.get("xp"), held_grip(env, pilot, "key1"))
        if how == "v":      # the pad rule
            ref = refuse_check(pc, r1, None, prm)
            if ref is not None:
                yield from rp_release(env, pilot)
                for kk in ("held_tok", "held_rel", "held_R", "held_g_open", "held_q", "untilt_q", "untilt_deg"):
                    extra.pop(kk, None)
                rec["pick"]["held"] = False
                rec["refused"] = ref
                rec["fail"] = "refused: " + ref["why"]
                return rec
        ok_rp = prm.get("repinch", True) and r1.get("xp") is not None
        extra["_rp_left"] = (prm.get("rp_max", 2) - len(reps)) if ok_rp else 0
        r2 = yield from hang_e(env, pilot, extra, prm)
        extra.pop("_rp_left", None)
        if not r2.get("weak"):
            break
        rp = {"n": len(reps) + 1, "xp": r1.get("xp"), "yaw": r1.get("yaw"), "how": how, "g_ref": r2.get("g_ref"),
              "t": _t(env)}
        reps.append(rp)
        yield from rp_release(env, pilot)
        for kk in ("held_tok", "held_rel", "held_R", "held_g_open", "held_q", "untilt_q", "untilt_deg"):
            extra.pop(kk, None)
        excl.append(r1.get("xp"))
    rec["hang"] = {k: r2.get(k) for k in ("order", "grip_min_lift", "held", "fail", "g_ref") if k in r2}
    if "fail" in r2:
        rec["fail"] = r2["fail"]
        p, q = np.asarray(pilot.last_p), np.asarray(pilot.last_q)
        for _k in range(int(0.3 / env.control_dt)):
            yield pilot.action(p, q, extra.get("held_g_open", 0.02) + 0.004)
        for kk in ("held_tok", "held_rel", "held_R", "held_g_open", "held_q"):
            extra.pop(kk, None)
        return rec
    r3 = yield from lay_k1(env, pilot, extra, prm)
    rec["lay"] = {k: r3.get(k) for k in ("dir", "hf_max", "fstop", "t_drag", "slow_steps", "apart", "lay_hang_mm")
                  if k in r3}
    return rec


# ── key 1 checked, recovered, pinched and held ───────────────────────────────────────────────────────────────────


def k1_loop(env, pilot, extra, prm):
    """Key 1 checked free before the pinch, recovered if not, checked again: up to n_rec recoveries.  Each round: if key
    1 has a free tip-end pinch (k1_free; else k1_free_f with the hand turned to its face) it is pinched (pinch_k1) and
    the loop ends when it holds; otherwise (or when the pinch did not hold) one recovery, chosen from what is free now:
    k1_route when key 1 is free at some station (vertical or turned), e_route when another part is (a neighbour round
    the band first), the sweep (sweep63) when nothing is.  A recovery that failed twice is not chosen again.  After a
    refused vertical pick the pile is settled; while that state stands (no point of any part moved deprio_mm since) no
    vertical pick is flown on it (no pinch at the check; k1_route not chosen when it would pick a vertical option).  The
    result holds every check and recovery (checks, recoveries)."""
    rec = {"checks": [], "recoveries": []}
    n_rec = prm.get("n_rec", 4)
    fails, used = {}, {}
    blocked = {}        # kind -> the parts' points when it failed before moving anything
    ref = None      # the refused state (the parts' points after the refusal)
    pa = dict(prm, free_stations=prm.get("any_stations", ANY_STATIONS))
    for i in range(n_rec + 1):
        ts = yield from settle(env, pilot, prm)
        fv = k1_free(env, prm)
        ff = [] if fv else k1_free_f(env, prm)
        c = {"i": i, "t": _t(env), "settle_s": ts, "free_v": len(fv), "free_f": len(ff), "cover": cover15(env)}
        rec["checks"].append(c)
        same = None
        if ref is not None:     # the refused state stands until some part has moved deprio_mm
            same = round(scene_moved_mm(env, ref["pts"]), 1)
            if same >= prm.get("deprio_mm", 10.0):
                ref, same = None, None
        final_f = prm.get("final_f", False)
        if fv and same is not None:
            pass        # the refused state stands: no pinch of key 1 is flown on it
        elif fv or (ff and final_f):
            r, gt = yield from pinch_k1(env, pilot, extra, prm, i, rec, fv)      # with the re-pinch
            if gt is not None and gt["ok"]:
                mark_pinch(env, pilot, extra)      # the reference: lifted, squeezed carry_n, as at the hand-off
                rec["held"], rec["n_rec"] = True, len(rec["recoveries"])
                return rec
            if fv and final_f and k1_free_f(env, prm):
                r = yield from pick_f(env, pilot, extra, prm)
                rec["pick"] = dict(_short(r, ("xp", "yaw", "sk", "tilt", "grip_ff", "gap_mm", "held")), how="f2",
                                   t=_t(env))
                if r.get("held"):
                    gt = yield from grip_test(env, pilot, extra, prm)
                    rec["pick"]["test"] = gt
                    if gt["ok"]:
                        mark_pinch(env, pilot, extra)      # the reference: lifted, squeezed carry_n, as at the hand-off
                        rec["held"], rec["n_rec"] = True, len(rec["recoveries"])
                        return rec
            if not rec["pick"].get("held"):
                rec["pick"]["tries"] = [r.get("tries"), (r.get("first") or {}).get("tries")]
            if r.get("refused"):        # the refused state; the pile settled before the next choice
                ref = {"pts": scene_pts(env), "t": _t(env)}
                yield from settle(env, pilot, prm)
        if i == n_rec:
            break
        kv = k1_free(env, pa)
        k_any = bool(kv or k1_free_f(env, pa))
        o_free = {t: len(part_free(env, t, prm)) for t in parts(env) if t not in ("ring", "key1")}
        if not any(o_free.values()):
            o_free = {t + "_f": len(part_free_f(env, t, prm)) for t in parts(env) if t not in ("ring", "key1")}
        r_free = sum(1 for b in plan_ring_face(env, prm) if b[0][0] == 0)
        order = list(prm.get("rec_first", []))
        if k_any and not (ref is not None and kv):      # no v pick again on the refused state
            order.append("k1_route")
        if any(o_free.values()):
            order.append("e_route")
        if r_free:
            order.append("ring_route")
        if not c["cover"]:
            order.append("swing")       # after the re-hangs, when nothing lies on key 1
        if c["cover"]:
            order.append("sweep")
        order += ["swing", "sweep"]
        # a recovery that failed before it moved anything (no IK, no free option) is not chosen
        # again until some part has moved deprio_mm (10 mm) since: the next one is tried instead
        skip = {}
        for k in dict.fromkeys(order):
            if k in blocked:
                mv = scene_moved_mm(env, blocked[k])
                if mv < prm.get("deprio_mm", 10.0):
                    skip[k] = round(mv, 1)
                else:
                    blocked.pop(k)
        kind = next((k for k in order if k not in skip and fails.get(k, 0) < prm.get("rec_fail_max", 2)
                     and used.get(k, 0) < prm.get("rec_use_max", 3)), None)
        if kind is None:
            break
        used[kind] = used.get(kind, 0) + 1
        r0 = {"i": i, "kind": kind, "k_any": k_any, "o_free": o_free, "r_free": r_free, "t0": _t(env)}
        if kind == "swing":
            r = yield from capped(env, pilot, k1_swing(env, pilot, extra, prm), prm)
            r0["res"] = _short(r, ("load", "side", "touched", "slide_ok", "key1_moved_mm", "yaw_change_deg", "fail"))
        elif kind == "ring_route":
            r = yield from capped(env, pilot, ring_route(env, pilot, extra, prm), prm)
            r0["res"] = _short(r, ("pick", "hang", "lay", "fail"))
        elif kind == "k1_route":
            r = yield from capped(env, pilot, k1_route(env, pilot, extra, prm), prm)
            r0["res"] = _short(r, ("how", "pick", "hang", "lay", "refused", "fail"))
            if r.get("refused"):        # the refused state
                ref = {"pts": scene_pts(env), "t": _t(env)}
        elif kind == "e_route":
            r = yield from capped(env, pilot, e_route(env, pilot, extra, dict(prm, e_any=True)), prm)
            r0["res"] = _short(r, ("nbrs", "tok", "pick", "hang", "lay", "fail"))
        else:
            sw = sweep63 if prm.get("sweep63", True) else sweep15      # aimed at the cover
            r = yield from capped(env, pilot, sw(env, pilot, extra, dict(prm, pick_stations=K1_STATIONS)), prm)
            r0["res"] = _short(r, ("tok", "side", "shift_mm", "z_f_mm", "engage_mm", "tilt_deg", "down_ok", "sweep_ok",
                                   "why", "cover_before", "cover_after", "key1_moved_mm", "cover_moved_mm", "k1_touch",
                                   "skip", "fail"))
            if not r.get("sweep_ok") and "fail" not in r0["res"]:
                r0["res"]["fail"] = "sweep not done"
        for kk in ("held_tok", "held_rel", "held_R", "held_g_open", "held_q", "untilt_q", "untilt_deg"):
            extra.pop(kk, None)
        if "fail" in (r0.get("res") or {}):
            fails[kind] = fails.get(kind, 0) + 1
            if plan_fail(r0["res"]):
                blocked[kind] = scene_pts(env)      # retried only once the scene has changed
        r0["t_end"] = _t(env)
        r0["peak"] = round(float(np1(env._peak_force)[0]), 2)
        rec["recoveries"].append(r0)
    rec["fail"] = f"key 1 not held after {len(rec['recoveries'])} recoveries"
    return rec


def k1_hold(env, pilot, extra, prm):
    """k1_loop (key 1 checked free, recovered, pinched, grip-tested), then hold_s (lifted to h_lift, held t_hold, the
    strict pinch check at its end); when the hold fails, key 1 is put back down (put_down) and the loop runs again
    (n_rec_retry recoveries), at most hold_tries holds.  Its result carries the last hold's keys (t_hold_end, pinch,
    ...)."""
    rec = {"loops": [], "holds": [], "puts": []}
    n_try = prm.get("hold_tries", 2)
    for t in range(n_try):
        lp = yield from k1_loop(env, pilot, extra, prm if t == 0 else dict(prm, n_rec=prm.get("n_rec_retry", 2)))
        rec["loops"].append(lp)
        if not lp.get("held"):
            rec["fail"] = lp.get("fail", "key 1 not held")
            return rec
        h = yield from hold_s(env, pilot, extra, prm)
        rec["holds"].append(h)
        if "fail" not in h and not h.get("skipped"):
            rec.update({k: h[k] for k in ("check_lift", "grip_now", "grip_min_hold", "lows_mm", "t_hold_end", "peak",
                                          "peak_raw", "pinch") if k in h})
            rec["n_holds"] = t + 1
            return rec
        if t + 1 >= n_try:
            break
        if h.get("set_down") is not None:        # hold_s set key 1 down and let go already
            rec["puts"].append({"set_down": True})
            continue
        pd = yield from put_down(env, pilot, extra, prm)
        rec["puts"].append(pd)
    rec["fail"] = (rec["holds"][-1].get("fail") if rec["holds"] else None) or "hold failed"
    return rec


# ── the carry to a face, the bow pinch, the drag ─────────────────────────────────────────────────────────────────


def _legs_ok(env, legs, L_h, L_k, tip_clear, door_clear, k_clear, rec):
    for name in legs:
        ch = check16(env, legs[name], L_h, tip_clear, door_clear)
        ck = check16(env, legs[name], L_k, -1.0, k_clear) if L_k is not None else {"ok": True}
        rec["check_" + name] = {"hand": ch, "key": ck}
        if not (ch["ok"] and ck["ok"]):
            rec["fail"] = name + " not clear"
            return False
    return True


def carry19(env, pilot, extra, prm, wall_of=None):
    """Key 1, held, turned about the vertical to point at the face wall_of(env) gives (the door's front rail, wall, by
    default) and carried to a drop point in front of it, the chain to lie behind it: from the lifted hold when
    extra["lifted"] (the carry starts where the hand is commanded now), else after its own squeeze ramp to carry_n, lift
    (h_lift) and still hold.  Every leg is checked first."""
    if "rel" not in extra:
        return {"skipped": True}
    dt = env.control_dt
    F = prm.get("carry_n", 8.0)
    tip_clear, door_clear = prm.get("tip_clear", 0.0008), prm.get("door_clear", 0.002)
    k_clear = prm.get("key_door_clear", 0.0005)
    rec = {"lifted": bool(extra.get("lifted"))}
    L_h = local_pts(env, pilot)
    if extra.get("lifted"):
        p_up, q0 = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    else:
        F0 = extra.get("pick_F", 3.0)
        p0, q0 = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
        n = int(0.3 / dt)
        for k in range(n):
            yield pilot.action(p0, q0, servo_gap(pilot, F0 + (F - F0) * smooth((k + 1) / n)))
        h_lift = prm.get("h_lift", 0.11)
        p_up = p0 + UP * h_lift
        legs = {"lift": segment(p0, q0, p_up, q0, max(2, int(h_lift / prm.get("v_lift", 0.04) / dt)))}
        if not _legs_ok(env, legs, L_h, None, tip_clear, door_clear, k_clear, rec):
            return rec
        for p, q in legs["lift"]:
            yield pilot.action(p, q, servo_gap(pilot, F))
        for _k in range(int(prm.get("t_still", 0.8) / dt)):
            yield pilot.action(p_up, q0, servo_gap(pilot, F))
    # the turn about the vertical: key 1 pointed at the face
    p_w, nw, tw, _ = (wall_of or wall)(env)
    kp, R = key1_pose(env)
    psi0 = math.atan2(float(np.cross(unit(horiz(R[:, 0])), -nw) @ UP), float(unit(horiz(R[:, 0])) @ (-nw)))
    q7 = float(q_arm(env)[6])
    # of the turns that point key 1 at the face within yaw_tols (the smallest first), and each 2 pi round, the
    # first that leaves joint 7 0.1 rad inside its limits and that the controller's IK follows (check_leg:
    # the joints' margins, the lag; the hand over the table and off the door)
    psi = None
    for d in prm.get("yaw_tols", (0.0, 5.0, -5.0, 10.0, -10.0, 15.0, -15.0, 20.0, -20.0)):
        for c in (psi0 + math.radians(d), psi0 + math.radians(d) - math.copysign(2 * math.pi, psi0)):
            if Q_LO[6] + 0.1 < q7 - c < Q_HI[6] - 0.1:
                if prm.get("turn_ik", True):
                    q_c = mat_to_quat(axis_angle(UP, c) @ quat_to_mat(q0))
                    leg_c = segment(p_up, q0, p_up, q_c,
                                    max(2, int(abs(math.degrees(c)) / prm.get("w_turn", 20.0) / dt)))
                    ok_c, r_c, _ = check_leg(env, pilot, leg_c, L_h, hand_table=0.003, hand_door=0.01)
                    rec.setdefault("turn_checks", []).append([round(math.degrees(c)), r_c.get("why")])
                    if not ok_c:
                        continue
                psi, rec["yaw_off_deg"] = c, d
                break
        if psi is not None:
            break
    rec.update({"turn_deg": round(math.degrees(psi0), 1), "q7": round(q7, 2)})
    if psi is None:
        rec["fail"] = "turn out of joint 7's range"
        return rec
    rec["q7_end"] = round(q7 - psi, 2)
    q_g = mat_to_quat(axis_angle(UP, psi) @ quat_to_mat(q0))
    m = max(2, int(abs(math.degrees(psi)) / prm.get("w_turn", 20.0) / dt))
    L_k = local_pts(env, pilot, key=True)
    legs = {"turn": segment(p_up, q0, p_up, q_g, m)}
    if not _legs_ok(env, legs, L_h, L_k, tip_clear, door_clear, k_clear, rec):
        return rec
    for p, q in legs["turn"]:
        yield pilot.action(p, q, servo_gap(pilot, F))
    for _k in range(int(prm.get("t_still", 0.8) / dt)):
        yield pilot.action(p_up, q_g, servo_gap(pilot, F))
    # the goal, from key 1 as it hangs in the hand now
    g_m = pilot.grasp_now()
    Rw = quat_to_mat(q_g)
    K = verts(env.key) - g_m
    kc = key1_pose(env)[0] - g_m
    L_h, L_k = local_pts(env, pilot), local_pts(env, pilot, key=True)
    pin = np.asarray(extra["rel"])
    tip_x = float(((verts(env.key) - key1_pose(env)[0]) @ key1_pose(env)[1])[:, 0].max())
    gap = max(prm.get("relay_gap", 0.006), float(pin[0]) + FINGER_HALF_W - tip_x + prm.get("tow_clear", 0.006))
    gap += prm.get("lay_back", 0.0)
    # where along the face: from the door's geoms (pivot_spot), unless along_fixed
    along, span, z_rail = pivot_spot(env)
    if prm.get("along_fixed") is not None:
        along = prm["along_fixed"]
    rec["spot"] = {"t_mm": None if along is None else round(along * 1e3, 1),
                   "span_mm": None if span is None else [round(x * 1e3, 1) for x in span],
                   "rail_top_mm": round(z_rail * 1e3, 1)}
    if along is None:
        rec["fail"] = "no free spot along the face"
        return rec
    drop_dz = prm.get("drop_dz", 0.002)
    tail, tail_dz = prm.get("tail", 0.0), prm.get("tail_dz", 0.004)
    low1 = float(verts(env.key)[:, 2].min())
    hang = low1 - min(float(verts(p)[:, 2].min()) for t, p in parts(env).items() if t != "key1")
    h_drop = prm.get("h_drop", max(0.0, hang) + prm.get("drop_clear", 0.006))
    lead0 = prm.get("d_lead", prm.get("slope", 2.0) * h_drop)
    base = np1(env.robot.arm_ent.get_pos())

    def goal_at(t_along, gap):
        for _ in range(6):
            a = gap + float(p_w @ nw) - float((K @ nw).min())
            b = t_along + float(p_w @ tw) - float(kc @ tw)
            g = nw * a + tw * b
            g[2] = TABLE_Z + drop_dz - float(K[:, 2].min())
            W = g + L_h @ Rw.T
            g[2] += max(0.0, TABLE_Z + tip_clear + 0.0003 - float(W[:, 2].min()))
            if check16(env, [(g, q_g)], L_h, tip_clear, door_clear)["ok"]:
                return g, gap
            gap += 0.003
        return None, gap

    def lead_for(g_goal):
        # the drop point no nearer the arm's base than r_drop across the table: nearer, the elbow folds onto the
        # shoulder (link 5 on link 1); the lead turned lead_angles about the vertical off the face's normal (the
        # chain laid out behind key 1 at that angle), the first that reaches lead0, else the longest
        g_tail = g_goal + nw * tail + UP * (tail_dz if tail > 0 else 0.0)
        best_d = None
        for th in prm.get("lead_angles", (0.0,)):
            u = axis_angle(UP, math.radians(th)) @ nw
            d = lead0
            while d > 0.0 and float(np.linalg.norm((g_tail + u * d - base)[:2])) < prm.get("r_drop", 0.30):
                d = max(0.0, d - 0.005)
            if best_d is None or d > best_d[0] + 1e-6:
                best_d = (d, u, th)
            if d >= lead0 - 1e-6:
                break
        return best_d[0], g_tail, best_d[1], best_d[2]

    # of the spots along the free span (its middle first), the one leaving the longest lead (the chain laid out
    # behind key 1, not under it)
    cands = [along]
    if span is not None and prm.get("along_fixed") is None:
        cands += [x for x in np.arange(span[0], span[1] + 1e-6, 0.01) if abs(x - along) > 1e-6]
    best = None
    for t_along in cands:
        g_goal, gap_t = goal_at(t_along, gap)
        if g_goal is None:
            continue
        d_lead, g_tail, u_lead, th = lead_for(g_goal)
        if best is None or d_lead > best[0] + 1e-6:
            best = (d_lead, g_tail, g_goal, gap_t, t_along, u_lead, th)
        if d_lead >= lead0 - 1e-6:
            break
    if best is None:
        rec["fail"] = "no clear goal"
        return rec
    d_lead, g_tail, g_goal, gap, along, u_lead, th = best
    rec["gap_mm"] = round(gap * 1e3, 1)
    rec["spot"]["t_used_mm"] = round(along * 1e3, 1)
    g_drop = g_tail + u_lead * d_lead + UP * h_drop
    rec.update({"hang_mm": round(hang * 1e3, 1), "h_drop_mm": round(h_drop * 1e3, 1),
                "d_lead_mm": round(d_lead * 1e3, 1), "lead_deg": th})
    carry = segment(p_up, q_g, g_drop, q_g, max(2, int(np.linalg.norm(g_drop - p_up) / prm.get("v_carry", 0.05)
                                                       / dt)))
    if prm.get("carry_level") and float(p_up[2]) > float(g_drop[2]) + 0.001:
        # a hold raised over what lies under the carry (lay26 after the low hand-off): level to over the drop point,
        # then down to it
        p_lvl = np.array([g_drop[0], g_drop[1], p_up[2]])
        carry = (segment(p_up, q_g, p_lvl, q_g, max(2, int(np.linalg.norm(p_lvl - p_up) / prm.get("v_carry", 0.05)
                                                           / dt)))
                 + segment(p_lvl, q_g, g_drop, q_g, max(2, int((float(p_up[2]) - float(g_drop[2]))
                                                               / prm.get("v_lift", 0.04) / dt))))
    legs = {"carry": carry,
            "slant": segment(g_drop, q_g, g_tail, q_g,
                             max(2, int(max(np.linalg.norm(g_tail - g_drop) / prm.get("v_slant", 0.03), 2.0)
                                        / dt)))}
    if tail > 0:
        legs["tail"] = segment(g_tail, q_g, g_goal, q_g, max(2, int(tail / prm.get("v_tail", 0.02) / dt)))
    if not _legs_ok(env, legs, L_h, L_k, tip_clear, door_clear, k_clear, rec):
        return rec
    for name in legs:
        for p, q in legs[name]:
            yield pilot.action(p, q, servo_gap(pilot, F))
        if name == "carry":
            for _k in range(int(prm.get("t_still", 0.8) / dt)):
                yield pilot.action(g_drop, q_g, servo_gap(pilot, F))
    for _k in range(int(0.3 / dt)):
        yield pilot.action(g_goal, q_g, servo_gap(pilot, F))
    g0, g_open = servo_gap(pilot, F), prm.get("open_to", 0.012)
    pilot._c03_release = True
    n = int(0.4 / dt)
    for k in range(n):
        yield pilot.action(g_goal, q_g, g0 + (g_open - g0) * smooth((k + 1) / n))
    n = int(0.5 / dt)
    for k in range(n):
        yield pilot.action(g_goal + UP * 0.03 * smooth((k + 1) / n), q_g, g_open)
    for _k in range(int(prm.get("t_settle", 0.5) / dt)):
        yield pilot.action(g_goal + UP * 0.03, q_g, g_open)
    kp, R = key1_pose(env)
    kv = verts(env.key)
    rec.update({"z_up": round(float(R[2, 2]), 3), "tip_vs_face": round(float(R[:, 0] @ (-nw)), 3),
                "tip_face_mm": round(float(((kv - p_w) @ nw).min()) * 1e3, 2),
                "key1_high_mm": round((float(kv[:, 2].max()) - TABLE_Z) * 1e3, 2),
                "along_mm": round(float((kp - p_w) @ tw) * 1e3, 1),
                "front_mm": {t: round(float(((verts(p) - kp) @ R)[:, 0].max()) * 1e3, 1)
                             for t, p in parts(env).items() if t != "key1"},
                "peak": round(float(np1(env._peak_force)[0]), 2), "peak_raw": round(float(np1(env._peak_raw)[0]), 2)})
    return rec


def edge_overlap(env, pilot, step=0.0004):
    """The bow pinch's edge contact, each pad: key 1's surface within 1 mm of the pad's inner face (its edge, sampled
    step apart), seen along the pads' normal: [the height of it inside the pad's outline (mm, along the approach),
    its length inside it (mm, across), the area inside it (mm^2)]; the same for each finger frame's lowest 3 mm
    ("frames"); the fingertips over the table (mm), key 1's lowest point (mm) and the pad forces (N)."""
    gp = pilot.grasp_now()
    Rw = quat_to_mat(pilot._wrist()[1])
    a, c = Rw @ pilot.approach_w, Rw @ pilot.closing_w
    w = np.cross(a, c)
    K = np.concatenate([surface_points(H, step) for H in G._hulls(env.keychain["key1"])])
    ka, kw, kc = (K - gp) @ a, (K - gp) @ w, (K - gp) @ c
    hand = env.robot.hand_ent

    def under(V, a_lo=None):
        va, vw, vc = (V - gp) @ a, (V - gp) @ w, (V - gp) @ c
        if a_lo is not None:
            keep = va >= va.max() - a_lo
            va, vw, vc = va[keep], vw[keep], vc[keep]
        c_in = float(vc.min()) if float(vc.mean()) > 0 else float(vc.max())
        sel = np.abs(kc - c_in) <= 0.001
        if not sel.any():
            return None
        try:
            inside = Delaunay(np.c_[va, vw]).find_simplex(np.c_[ka[sel], kw[sel]]) >= 0
        except Exception:
            return None
        if not inside.any():
            return [0.0, 0.0, 0.0]
        A, W = ka[sel][inside], kw[sel][inside]
        cells = {(int(x // step), int(y // step)) for x, y in zip(A, W, strict=False)}
        return [round(float(np.ptp(A)) * 1e3, 2), round(float(np.ptp(W)) * 1e3, 1),
                round(len(cells) * step * step * 1e6, 1)]

    pads = [under(np.concatenate([np1(g.get_verts()).reshape(-1, 3) for g in hand.get_link(n).geoms]))
            for n in env.robot.gripper.tactile_links]
    frames = []
    for link in hand.links:
        if "aloha_frame" in link.name:
            frames.append(under(np.concatenate([np1(g.get_verts()).reshape(-1, 3) for g in link.geoms]), 0.003))
    tips = min(float(np1(g.get_verts()).reshape(-1, 3)[:, 2].min()) for link in hand.links for g in link.geoms)
    return {"cover_mm": pads, "frames": frames, "key_low_mm": round((float(K[:, 2].min()) - TABLE_Z) * 1e3, 2),
            "tips_mm": round((tips - TABLE_Z) * 1e3, 2), "pads_N": [round(f, 2) for f in pilot.pad_forces()]}


def pinch_x(env, pilot, step=0.0004, out_tol=0.0003, in_tol=0.0005):
    """Where along key 1's axis the pads hold it (m, key 1's frame): the middle of its edge points that lie on
    either pad's inner face (out_tol in front of it to in_tol into it) and inside the pad's outline; None if none."""
    gp = pilot.grasp_now()
    Rw = quat_to_mat(pilot._wrist()[1])
    a, c = Rw @ pilot.approach_w, Rw @ pilot.closing_w
    w = np.cross(a, c)
    K = np.concatenate([surface_points(H, step) for H in G._hulls(env.keychain["key1"])])
    ka, kw, kc = (K - gp) @ a, (K - gp) @ w, (K - gp) @ c
    kp, R = key1_pose(env)
    xs = []
    for n in env.robot.gripper.tactile_links:
        V = np.concatenate([np1(g.get_verts()).reshape(-1, 3) for g in env.robot.hand_ent.get_link(n).geoms])
        va, vw, vc = (V - gp) @ a, (V - gp) @ w, (V - gp) @ c
        inward = 1.0 if float(vc.mean()) > 0 else -1.0
        c_in = float(vc.min()) if inward > 0 else float(vc.max())
        d = (kc - c_in) * inward
        sel = (d >= -in_tol) & (d <= out_tol)
        if not sel.any():
            continue
        try:
            inside = Delaunay(np.c_[va, vw]).find_simplex(np.c_[ka[sel], kw[sel]]) >= 0
        except Exception:
            continue
        xs.extend(((K[sel][inside] - kp) @ R[:, 0]).tolist())
    return 0.5 * (min(xs) + max(xs)) if xs else None


def pivot_spot(env, depth=0.0105, z_free=0.0005, reach=0.022):
    """Where along the face to stand key 1 up, from the door's geoms as they are now: the door's frame and leaf boxes
    in the face's frame (s out of the face, t along it from the lock); the face's profile, at each t, the highest
    box within depth in front of the leaf (s from -depth to 0); the spans of t where that profile is no higher than
    the rail's top (+ z_free) over reach either side; the middle of the longest.  Returns (t, the span, the rail's
    top over the table), m."""
    p_w, nw, tw, _ = wall(env)
    boxes = []
    for o, R, lo, hi in door_boxes(env):
        C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        W = o + C @ R.T
        s, t, z = (W - p_w) @ nw, (W - p_w) @ tw, W[:, 2] - TABLE_Z
        boxes.append((s.min(), s.max(), t.min(), t.max(), z.min(), z.max()))
    B = np.array(boxes)
    # the rail: the box at the face (s reaching 0) that runs longest along it
    at_face = B[B[:, 1] > -0.0005]
    rail = at_face[np.argmax(at_face[:, 3] - at_face[:, 2])]
    z_rail = float(rail[5])
    ts = np.arange(rail[2], rail[3], 0.001)
    front = B[(B[:, 1] > -depth) & (B[:, 0] < 0.0)]
    prof = np.array([max([z_rail] + [float(b[5]) for b in front if b[2] <= t <= b[3]]) for t in ts])
    ok = prof <= z_rail + z_free
    # spans of free t, each shrunk by reach at both ends
    spans, i = [], 0
    while i < len(ts):
        if ok[i]:
            j = i
            while j + 1 < len(ts) and ok[j + 1]:
                j += 1
            if ts[j] - ts[i] > 2 * reach:
                spans.append((float(ts[i]) + reach, float(ts[j]) - reach))
            i = j + 1
        else:
            i += 1
    if not spans:
        return None, None, z_rail
    best = max(spans, key=lambda sp: sp[1] - sp[0])
    return 0.5 * (best[0] + best[1]), best, z_rail


def bow_hits(env, plans, margin=0.0005, ztol=0.0002, brush_in=0.0025, brush_over=0.001):
    """Each bow pinch plan's finger-volume hits on the other parts' dense surfaces (finger_hits's volume), split:
    the ring's points within brush_in of the closed finger's inner face (inside the open finger's: the finger comes
    down past them) and more than brush_over over key 1's top (the closing finger pushes that wire in over the bow,
    nothing is pinched against the bow's edge), and the rest.  {station: {"all", "brush", "real", "by_part": {part:
    [all, brush, the rest's |u| - half (mm) and height (mm) ranges]}}}."""
    D = dense(env, skip=("key1",))
    k_top = float(verts(env.key)[:, 2].max())
    out = {}
    for _, (tip, u, half, _), xp in plans:
        r = {"all": 0, "brush": 0, "by_part": {}}
        for tok, P in D.items():
            d = P - tip
            lu, lv, h = np.abs(d @ u), d @ (np.cross(u, UP) * -1.0), d @ UP
            m = ((h >= -ztol) & (h <= FINGER_H)
                 & (np.abs(lv) <= FINGER_HALF_W + FINGER_W_SLOPE * np.maximum(h, 0.0) + margin))
            outer = half + G.OPEN_CLEAR + G.FINGER_TIP_T + G.FINGER_SLOPE * np.maximum(h, 0.0) + margin
            m &= (lu >= half - margin) & (lu <= outer)
            n = int(m.sum())
            if not n:
                continue
            bm = m & (lu < half + brush_in) & (P[:, 2] > k_top + brush_over) if tok == "ring" else np.zeros_like(m)
            b = int(bm.sum())
            r["all"] += n
            r["brush"] += b
            rm = m & ~bm
            r["by_part"][tok] = [n, b] + ([round(float((lu[rm] - half).min()) * 1e3, 1),
                                           round(float((lu[rm] - half).max()) * 1e3, 1),
                                           round((float(P[rm, 2].min()) - TABLE_Z) * 1e3, 1),
                                           round((float(P[rm, 2].max()) - TABLE_Z) * 1e3, 1)] if rm.any() else [])
        r["real"] = r["all"] - r["brush"]
        out[round(xp, 4)] = r
    return out


def bow_hits_open(env, plans, o, margin=0.0005, ztol=0.0002, trap_over=0.003):
    """Each bow pinch plan opened o past the bow's edges (each side): the other parts' dense points where the open
    fingers come down ("land": within each finger's own volume there) and those in the closing fingers' sweep that
    lie no higher than trap_over over key 1's top ("trap": they would be pinched against the edge); the ring's wire
    higher in the sweep is pushed in over the bow.  {station: {"land", "trap", "swept", "by_part"}}."""
    D = dense(env, skip=("key1",))
    k_top = float(verts(env.key)[:, 2].max())
    out = {}
    for _, (tip, u, half, _), xp in plans:
        r = {"land": 0, "trap": 0, "swept": 0, "by_part": {}}
        for tok, P in D.items():
            d = P - tip
            lu, lv, h = np.abs(d @ u), d @ (np.cross(u, UP) * -1.0), d @ UP
            m = ((h >= -ztol) & (h <= FINGER_H)
                 & (np.abs(lv) <= FINGER_HALF_W + FINGER_W_SLOPE * np.maximum(h, 0.0) + margin))
            inner = half + o
            outer = inner + G.FINGER_TIP_T + G.FINGER_SLOPE * np.maximum(h, 0.0) + margin
            land = m & (lu >= inner - margin) & (lu <= outer)
            sweep = m & (lu >= half - margin) & (lu < inner - margin)
            trap = sweep & ((P[:, 2] <= k_top + trap_over) | (tok != "ring"))
            n_l, n_t, n_s = int(land.sum()), int(trap.sum()), int((sweep & ~trap).sum())
            if n_l or n_t or n_s:
                r["by_part"][tok] = [n_l, n_t, n_s]
            r["land"] += n_l
            r["trap"] += n_t
            r["swept"] += n_s
        out[round(xp, 4)] = r
    return out


def bow21(env, pilot, extra, prm):
    """The bow pinch opened as wide as the ring needs: of the stations and openings (opens: each side past the bow's
    edges) whose open fingers come down on nothing and whose closing sweep would pinch nothing against the edge
    (bow_hits_open; the ring's wire over the bow's top is pushed in over it), the smallest opening, then the station
    nearest x_pref.  A joint path to the hover over it (jtrap17), the approach tilted bow_tilt from straight down
    towards key 1's tip, the trim measured again just over the pinch, a guarded last descent (v_slow); close
    (close_on_key), ramp to pivot_n."""
    dt = env.control_dt
    st = prm.get("stations", (-0.014, -0.013, -0.012, -0.011, -0.010, -0.009, -0.008))
    plans = plan_blade(env, stations=st, dz=prm.get("dz", 0.0005))
    by_xp = {round(b[2], 4): b for b in plans}
    rec = {"tries": {}}
    pick = None
    for o in prm.get("opens", (OPEN_CLEAR, OPEN_CLEAR + 0.003, OPEN_CLEAR + 0.006, OPEN_CLEAR + 0.009)):
        hits = bow_hits_open(env, plans, o)
        rec["tries"][str(round(o * 1e3, 1))] = {str(k): [v["land"], v["trap"], v["swept"]] for k, v in hits.items()}
        free = [xp for xp, r in hits.items() if r["land"] == 0 and r["trap"] == 0]
        if free:
            xp = min(free, key=lambda x: abs(x - prm.get("x_pref", -0.0135)))
            pick = (o, xp, hits[xp])
            break
    if pick is None:
        rec["fail"] = "bow blocked at every opening"
        return rec
    o, xp, hit = pick
    _, (tip, u, half, _), _ = by_xp[xp]
    rec.update({"open_mm": round(o * 1e3, 1), "xp": xp, "hits": hit["by_part"]})
    kp, R = key1_pose(env)
    s = 1.0 if R[2, 2] >= 0 else -1.0
    # the approach tilted bow_tilt deg (face up; bow_tilt_fd face down) from straight down towards key 1's tip, about
    # the closing axis: at the seat the wrist rides higher over the leaf (the insert's link7 clearance, ~2.4 mm/deg)
    tilt = math.radians(prm.get("bow_tilt", 0.0) if s > 0 else prm.get("bow_tilt_fd", 0.0))
    a_dn = -UP * math.cos(tilt) + unit(horiz(R[:, 0])) * math.sin(tilt)
    rec["tilt_deg"] = round(math.degrees(tilt), 1)
    g_open = 2.0 * (half + o)
    gp = tip + UP * pilot.tip_reach
    # the hand's lowest point (the fingertips) at least tip_floor over the table
    L_h = local_pts(env, pilot)
    off = np.zeros(3)
    for sign in (1.0, -1.0):
        z_m = check16(env, [(gp + off, pilot.quat_for(a_dn, sign * u))], L_h, -1.0, -1.0)["z_min_mm"] * 1e-3
        gp = gp + UP * max(0.0, prm.get("tip_floor", 0.0003) - z_m)
    rec["tips_over_mm"] = round(check16(env, [(gp + off, pilot.quat_for(a_dn, u))], L_h, -1.0, -1.0)["z_min_mm"],
                                2)
    rec["trim_mm"] = (np.asarray(pilot.trim, float) * 1e3).round(2).tolist()
    hover = gp + UP * prm.get("hover", 0.05)
    opts = []
    for sign in (1.0, -1.0):
        q = pilot.quat_for(a_dn, sign * u)
        sols = ik_near(env, pilot, hover, q, list(SEED_DOWN.values()))
        if not sols:
            continue
        q7 = float(sols[0][6])
        if s < 0:
            room = min(q7 - Q_LO[6], Q_HI[6] - (q7 + TURN_NEED))
        else:
            room = min(q7 - math.pi - Q_LO[6], Q_HI[6] - (q7 - math.pi + TURN_NEED), Q_HI[6] - q7)
        opts.append((room, sign, q, sols[0]))
    if not opts:
        rec["fail"] = "no IK over the bow"
        return rec
    opts.sort(key=lambda t: -t[0])
    if prm.get("bow_pick") is not None:
        # the hand's sign by the path after the pinch: prm["bow_pick"](env, pilot, gp, q, sol, xp, hover) gives a
        # score (the larger the better) or None where that path does not clear
        scored, rec["pick"] = [], {}
        for room_, sign_, q_, sol_ in opts:
            sc, why_ = prm["bow_pick"](env, pilot, gp, q_, sol_, xp, hover)
            rec["pick"]["%+d" % sign_] = why_
            if sc is not None:
                scored.append((sc, room_, sign_, q_, sol_))
        if not scored:
            rec["fail"] = "no bow sign clears the path after it"
            return rec
        scored.sort(key=lambda t: -t[0])
        opts = [t[1:] for t in scored]
    room, sign, q, sol = opts[0]
    rec.update({"s": s, "room_deg": round(math.degrees(room)), "q7": round(float(sol[6]), 2),
                "g_open_mm": round(g_open * 1e3, 1)})
    p0 = np.asarray(pilot.last_p)
    if p0[2] < hover[2]:
        yield from go(pilot, p0, np.array([p0[0], p0[1], hover[2]]), np.asarray(pilot.last_q),
                      np.asarray(pilot.last_q), 0.4, gap=g_open)
    yield from jtrap17(env, pilot, sol, gap=g_open, rec=rec)
    pilot.bias = np.zeros(3)
    yield from pilot.reach(hover, q, g_open, timeout=prm.get("t_reach", 0.8))
    # the fingers fully open (they open slower than the arm moves), then measured as they are: the pinch height
    # again, the fingertips tip_floor over the table
    for _k in range(int(prm.get("t_open", 1.5) / dt)):
        if abs(pilot.gap_now() - g_open) < 0.0003:
            break
        yield pilot.action(hover, q, g_open)
    rec["gap_at_hover_mm"] = round(pilot.gap_now() * 1e3, 2)
    off = np.asarray(pilot.bias, float)
    z_m = check16(env, [(gp + off, q)], local_pts(env, pilot), -1.0, -1.0)["z_min_mm"] * 1e-3
    gp = gp + UP * (prm.get("tip_floor", 0.0003) - z_m)
    rec["tips_over_open_mm"] = round(z_m * 1e3, 2)
    yield from pilot.move(hover, gp + UP * 0.010, q, g_open, prm.get("t_near", 0.5))
    # the arm's tracking error measured again just over the clamp, in free space (reach integrates it into the
    # trim): the trim found at the hover is a millimetre or so off this low, enough to press the finger frames
    # into the table
    dz_r = prm.get("retrim_dz", 0.003)
    yield from pilot.reach(gp + UP * dz_r, q, g_open, timeout=prm.get("t_retrim", 0.8))
    rec["trim_low_mm"] = (np.asarray(pilot.trim, float) * 1e3).round(2).tolist()
    pre = prm.get("clamp_pre", 0.001)
    ok, at = yield from guarded(pilot, gp + UP * dz_r, gp + UP * pre, q, g_open, prm.get("v_slow", 0.01),
                                prm.get("f_guard", 3.0))
    rec["down_ok"] = ok
    if not ok:
        yield from pilot.move(np.asarray(pilot.last_p), np.asarray(pilot.last_p) + UP * 0.03, q, g_open, 0.5)
        rec["fail"] = "the last descent met something"
        return rec
    # the arm settles a few tenths of a millimetre off its last waypoint this low (0.3 to 0.8 mm under it over
    # the clamp on seed 0, where the finger frames then met the table at 52 N as the close began; lifted 0.5 mm
    # off it, the pads held 1.6 mm of the bow's edge and lost the key on the stand-up): the clamp height is set
    # on the measured pose, held until it settles, the fingertips' height measured and the command corrected by
    # the difference, a few times
    p_cmd = gp + UP * pre
    L_set = local_pts(env, pilot)
    tips = []
    for _ in range(prm.get("clamp_iters", 4)):
        for _k in range(int(prm.get("clamp_hold", 0.3) / dt)):
            yield pilot.action(p_cmd, q, g_open)
        z_t = check16(env, [(pilot.grasp_now(), q)], L_set, -1.0, -1.0)["z_min_mm"] * 1e-3
        tips.append(round(z_t * 1e3, 2))
        err = prm.get("clamp_tips", 0.00025) - z_t
        if abs(err) < prm.get("clamp_tol", 0.0001):
            break
        p_new = p_cmd + UP * err
        n_m = max(2, int(prm.get("clamp_move", 0.2) / dt))
        for k in range(n_m):
            yield pilot.action(p_cmd + (p_new - p_cmd) * smooth((k + 1) / n_m), q, g_open)
        p_cmd = p_new
    rec["clamp_tips_mm"] = tips
    rec["clamp_dz_mm"] = round(float(p_cmd[2] - gp[2]) * 1e3, 2)
    gp = p_cmd
    yield from close_on_key(pilot, gp, q, g_open, prm.get("squeeze", 3.0), hold=0.15)
    p = gp + pilot.bias
    pilot.bias = np.zeros(3)
    F = prm.get("pivot_n", 1.5)
    n = int(0.3 / dt)
    for k in range(n):
        yield pilot.action(p, q, servo_gap(pilot, 3.0 + (F - 3.0) * smooth((k + 1) / n)))
    extra.update({"q_key": q, "F": F, "c_dir": quat_to_mat(q) @ pilot.closing_w, "s": s, "xp": xp})
    rec.update({"f": [round(x, 2) for x in pilot.pad_forces()], "gap_mm": round(pilot.gap_now() * 1e3, 2),
                "x_pinch_mm": None if pinch_x(env, pilot) is None else round(pinch_x(env, pilot) * 1e3, 1),
                "edge": edge_overlap(env, pilot), "ring_after": bow_hits(env, plans)[xp]["real"]})
    return rec


def drag19(env, pilot, extra, prm):
    """Key 1 pulled tip first along the table to the face, so that the ring and the other parts trail behind its bow:
    pinched top-down by its blade (of drag_stations, the first whose open fingers come down on nothing and whose
    closing sweep pinches nothing, bow_hits_open), turned about the pinch onto the face's normal, pulled along it
    until its tip is tip_face from the face (its fingers' front face_clear off it); let go, rise.  Each leg is
    checked against the table and the door first."""
    dt = env.control_dt
    rec = {}
    p_w, nw, tw, _ = wall(env)
    kp, R = key1_pose(env)
    K = verts(env.key)
    tip_face0 = float(((K - p_w) @ nw).min())
    rec["tip_face0_mm"] = round(tip_face0 * 1e3, 1)
    st_x = prm.get("drag_stations", (0.016, 0.013, 0.010, 0.007, 0.004))
    plans = plan_blade(env, stations=st_x, dz=prm.get("dz", 0.0005))
    by_xp = {round(b[2], 4): b for b in plans}
    pick = None
    rec["tries"] = {}
    for o in prm.get("drag_opens", (OPEN_CLEAR, OPEN_CLEAR + 0.003)):
        hits = bow_hits_open(env, plans, o)
        rec["tries"][str(round(o * 1e3, 1))] = {str(k): [v["land"], v["trap"]] for k, v in hits.items()}
        free = [xp for xp in st_x if round(xp, 4) in hits and hits[round(xp, 4)]["land"] == 0
                and hits[round(xp, 4)]["trap"] == 0]
        if free:
            pick = (o, round(free[0], 4))
            break
    if pick is None:
        rec["fail"] = "blade blocked"
        return rec
    o, xp = pick
    _, (tip, u, half, _), _ = by_xp[xp]
    g_open = 2.0 * (half + o)
    gp = tip + UP * pilot.tip_reach
    v = unit(horiz(R[:, 0]))
    if prm.get("drag_free") is not None:
        # a free pull along key 1's own tip direction (no face): drag_free metres; turned drag_free_turn
        # degrees about the pinch first (the pull away from the door)
        u_pull = axis_angle(UP, math.radians(prm.get("drag_free_turn", 0.0))) @ v
        nw = -u_pull
        p_w = kp + u_pull * 1.0
    psi = math.atan2(float(np.cross(v, -nw) @ UP), float(v @ (-nw)))
    rec.update({"xp": xp, "open_mm": round(o * 1e3, 1), "turn_deg": round(math.degrees(psi), 1)})
    if abs(psi) > math.radians(prm.get("drag_turn_max", 30.0)):
        rec["fail"] = "key 1 too far off the face's normal"
        return rec
    L_h = local_pts(env, pilot)
    off = np.zeros(3)
    z_m = check16(env, [(gp + off, pilot.quat_for(-UP, u))], L_h, -1.0, -1.0)["z_min_mm"] * 1e-3
    gp = gp + UP * max(0.0, prm.get("tip_floor", 0.0003) - z_m)
    hover = gp + UP * prm.get("hover", 0.05)
    # the pull: after the turn the key's tip runs along -nw; its end tip_face off the face, the fingers' front
    # face_clear off it
    Rz = axis_angle(UP, psi)
    K_t = (K - gp) @ Rz.T + gp
    tip_face_t = float(((K_t - p_w) @ nw).min())
    fx = xp + FINGER_HALF_W - float(((K - kp) @ R)[:, 0].max())
    end = max(prm.get("tip_face", 0.004), fx + prm.get("face_clear", 0.003))
    d_pull = tip_face_t - end
    if prm.get("drag_free") is not None:
        d_pull = float(prm["drag_free"])
    rec.update({"pull_mm": round(d_pull * 1e3, 1), "tip_face_end_mm": round(end * 1e3, 1)})
    if d_pull < prm.get("pull_min", 0.02):
        rec["fail"] = "too near the face to pull"
        return rec
    opts = []
    for sign in (1.0, -1.0):
        q = pilot.quat_for(-UP, sign * u)
        q_t = mat_to_quat(Rz @ quat_to_mat(q))
        sols = ik_near(env, pilot, hover, q, list(SEED_DOWN.values()))
        if not sols:
            continue
        q7 = float(sols[0][6])
        room = min(q7 - Q_LO[6], Q_HI[6] - q7, (q7 - psi) - Q_LO[6], Q_HI[6] - (q7 - psi))
        opts.append((room, sign, q, q_t, sols[0]))
    if not opts:
        rec["fail"] = "no IK over the blade"
        return rec
    room, sign, q, q_t, sol = max(opts, key=lambda t: t[0])
    rec.update({"room_deg": round(math.degrees(room)), "q7": round(float(sol[6]), 2)})
    if room < 0.05:
        rec["fail"] = "the turn leaves joint 7's range"
        return rec
    g_end = gp - nw * d_pull
    n_turn = max(2, int(abs(math.degrees(psi)) / prm.get("w_drag_turn", 20.0) / dt))
    n_pull = max(2, int(d_pull / prm.get("v_pull", 0.02) / dt))
    legs = {"turn": segment(gp, q, gp, q_t, n_turn), "pull": segment(gp, q_t, g_end, q_t, n_pull),
            "rise": segment(g_end, q_t, g_end + UP * 0.03, q_t, 10)}
    for name, leg in legs.items():
        c = check16(env, [(p + off, qq) for p, qq in leg], L_h, prm.get("tip_clear_drag", 0.0001),
                    prm.get("door_clear", 0.002))
        rec["check_" + name] = c
        if not c["ok"]:
            rec["fail"] = name + " not clear"
            return rec
    p0 = np.asarray(pilot.last_p)
    if p0[2] < hover[2]:
        yield from go(pilot, p0, np.array([p0[0], p0[1], hover[2]]), np.asarray(pilot.last_q),
                      np.asarray(pilot.last_q), 0.4, gap=g_open)
    yield from jtrap17(env, pilot, sol, gap=g_open, rec=rec)
    pilot.bias = np.zeros(3)
    yield from pilot.reach(hover, q, g_open, timeout=prm.get("t_reach", 0.8))
    for _k in range(int(prm.get("t_open", 1.5) / dt)):
        if abs(pilot.gap_now() - g_open) < 0.0003:
            break
        yield pilot.action(hover, q, g_open)
    off = np.asarray(pilot.bias, float)
    z_m = check16(env, [(gp + off, q)], local_pts(env, pilot), -1.0, -1.0)["z_min_mm"] * 1e-3
    gp = gp + UP * (prm.get("tip_floor", 0.0003) - z_m)
    yield from pilot.move(hover, gp + UP * 0.010, q, g_open, prm.get("t_near", 0.5))
    # the tracking error measured again just over the clamp (as bow21)
    dz_r = prm.get("retrim_dz", 0.003)
    yield from pilot.reach(gp + UP * dz_r, q, g_open, timeout=prm.get("t_retrim", 0.8))
    rec["trim_low_mm"] = (np.asarray(pilot.trim, float) * 1e3).round(2).tolist()
    ok, at = yield from guarded(pilot, gp + UP * dz_r, gp, q, g_open, prm.get("v_slow", 0.01),
                                prm.get("f_guard", 3.0))
    rec["down_ok"] = ok
    if not ok:
        yield from pilot.move(np.asarray(pilot.last_p), np.asarray(pilot.last_p) + UP * 0.03, q, g_open, 0.5)
        rec["fail"] = "the last descent met something"
        return rec
    yield from close_on_key(pilot, gp, q, g_open, prm.get("squeeze", 3.0), hold=0.15)
    p = gp + pilot.bias
    pilot.bias = np.zeros(3)
    F = prm.get("drag_n", 6.0)
    n = int(0.3 / dt)
    for k in range(n):
        yield pilot.action(p, q, servo_gap(pilot, 3.0 + (F - 3.0) * smooth((k + 1) / n)))
    dp = p - gp
    for name in ("turn", "pull"):
        fmax = 0.0
        for pp, qq in legs[name]:
            yield pilot.action(pp + dp, qq, servo_gap(pilot, F))
            fmax = max(fmax, float(np.linalg.norm(pilot.hand_force())))
        rec[name + "_fmax"] = round(fmax, 2)
    for _k in range(int(0.3 / dt)):
        yield pilot.action(g_end + dp, q_t, servo_gap(pilot, F))
    g0 = servo_gap(pilot, F)
    if prm.get("drag_keep"):
        # key 1 kept in the hand for the stage after
        pilot.grip_gap = g0
        rec["kept"] = True
        return rec
    pilot._c03_release = True
    n = int(0.4 / dt)
    for k in range(n):
        yield pilot.action(g_end + dp, q_t, g0 + (g_open - g0) * smooth((k + 1) / n))
    yield from go(pilot, g_end + dp, g_end + dp + UP * 0.03, q_t, q_t, 0.6, gap=g_open)
    for _k in range(int(prm.get("t_settle", 0.5) / dt)):
        yield pilot.action(g_end + dp + UP * 0.03, q_t, g_open)
    kp, R = key1_pose(env)
    K = verts(env.key)
    rec.update({"z_up": round(float(R[2, 2]), 3), "tip_face_mm": round(float(((K - p_w) @ nw).min()) * 1e3, 2),
                "key1_high_mm": round((float(K[:, 2].max()) - TABLE_Z) * 1e3, 2),
                "front_mm": {t: round(float(((verts(pp) - kp) @ R)[:, 0].max()) * 1e3, 1)
                             for t, pp in parts(env).items() if t != "key1"},
                "peak": round(float(np1(env._peak_force)[0]), 2), "peak_raw": round(float(np1(env._peak_raw)[0]), 2)})
    return rec


# ── rigid turns, the carry legs, the face-down lay ───────────────────────────────────────────────────────────────


def _rot_about(c, ax, ang, p, Rw, m):
    """m poses turning the grasp pose (p, Rw) about the line through c along ax by ang (smooth)."""
    out = []
    for k in range(m):
        Rr = axis_angle(ax, ang * smooth((k + 1) / m))
        out.append((c + Rr @ (p - c), mat_to_quat(Rr @ Rw)))
    return out


def _turn_t(ang, prm, t_min=0.0):
    """The time (s) for a smoothstep turn by ang (rad) that stays under turn_rate (deg/s) at its peak (1.5x its
    mean rate), at least t_min: the arm controller loses the path where a fast turn asks a joint for more than its
    step cap (the relay ran 150 mm off it)."""
    return max(t_min, 1.5 * abs(ang) / math.radians(prm.get("turn_rate", 25.0)))


def _pitch_legs(kp, R, xp, p0, q0, n_s, prm, dt):
    """pitch26's legs from the bow pinch (p0, q0) on key 1 (kp, R) pinched at xp along its axis: lifted
    pitch_lift, turned about the vertical through the pinch until its tip points along n_s, turned tip down about
    the closing axis through the pinch, both turns timed by _turn_t (the pitch at least pitch_t).  [(yaw, pitch
    angle, lift, yaw leg, pitch leg)] for the yaw either way round."""
    dz = prm.get("pitch_lift", 0.07)
    c1 = kp + R[:, 0] * xp + UP * dz
    p1 = np.asarray(p0, float) + UP * dz
    lift = segment(p0, q0, p1, q0, max(2, int(dz / prm.get("v_lift", 0.03) / dt)))
    v = unit(R[:, 0] - UP * float(R[:, 0] @ UP))
    psi0 = math.atan2(float(np.cross(v, n_s) @ UP), float(v @ n_s))
    out = []
    for psi in (psi0, psi0 - math.copysign(2 * math.pi, psi0)):
        yaw = _rot_about(c1, UP, psi, p1, quat_to_mat(q0), max(2, int(_turn_t(psi, prm) / dt)))
        p2, Rw2 = yaw[-1][0], quat_to_mat(yaw[-1][1])
        R2 = axis_angle(UP, psi) @ R
        y_ax = unit(R2[:, 1] - UP * float(R2[:, 1] @ UP))
        ang = math.atan2(float(np.cross(R2[:, 0], -UP) @ y_ax), float(R2[:, 0] @ -UP))
        n_p = max(2, int(_turn_t(ang, prm, prm.get("pitch_t", 3.0)) / dt))
        out.append((psi, ang, lift, yaw, _rot_about(c1, y_ax, ang, p2, Rw2, n_p)))
    return out


def _leg_n(dist, dt, prm, t_min=0.0):
    """Steps for a smoothstep leg dist (m) long whose peak speed (1.5x its mean) stays under leg_v (m/s), at least
    t_min (s): the carry's legs held to the expert's 0.08 m/s (seed 1: the rise to z_safe in 0.8 s asked a joint for
    more than DQ_MAX)."""
    return max(1, int(t_min / dt), int(math.ceil(1.5 * dist / prm.get("leg_v", 0.08) / dt)))


def _carry_poses(env, p3, R3, p_k, R_k, prm, low, way):
    """The carry to the lock (up to z_safe, over the plug turning on the way, down to ABOVE over it, in to side_in deep)
    from the pitched pose (p3, R3), key 1 at (p_k, R_k) in the wrist frame, the parts' lowest point low; way 0 or 1: the
    yaw either way round; the carry's turn timed by _turn_t (at least t_carry).  Returns (yaw, legs)."""
    dt = env.control_dt
    seat_p, seat_q = (np1(x) for x in env.seat_pose())
    _, up = (np1(x) for x in env.plug_axis())
    Rw1 = quat_to_mat(seat_q) @ R_k.T
    DEPTH, ENTRY = 0.0255, prm.get("entry", 0.003)
    ABOVE = DEPTH + ENTRY + prm.get("above", 0.02)
    p1 = seat_p + up * ABOVE - Rw1 @ p_k
    z_safe = max(float(p3[2]), float(p3[2]) - low + prm.get("safe_z", 0.11))
    psi, (ax, ang) = _yaw_between(R3, Rw1)
    if way:
        psi = psi - math.copysign(2 * math.pi, psi)
    q3 = mat_to_quat(R3)
    up_pt, over = np.array([p3[0], p3[1], z_safe]), np.array([p1[0], p1[1], z_safe])
    n = max(int(_turn_t(abs(psi) + abs(ang), prm, prm.get("t_carry", 2.5)) / dt),
            _leg_n(float(np.linalg.norm(over - up_pt)), dt, prm))
    legs = {"up": segment(p3, q3, up_pt, q3, _leg_n(abs(z_safe - float(p3[2])), dt, prm, 0.8)),
            "carry": [(up_pt + (over - up_pt) * smooth((k + 1) / n),
                       mat_to_quat(axis_angle(ax, smooth((k + 1) / n) * ang)
                                   @ axis_angle(UP, smooth((k + 1) / n) * psi) @ R3)) for k in range(n)]}
    legs["down"] = segment(over, legs["carry"][-1][1], p1, mat_to_quat(Rw1),
                           _leg_n(float(np.linalg.norm(p1 - over)), dt, prm, 1.0))
    pe = seat_p + up * (DEPTH - prm.get("side_in", 0.015)) - Rw1 @ p_k
    legs["insert"] = segment(p1, mat_to_quat(Rw1), pe, mat_to_quat(Rw1),
                             int(max(0.5, (ABOVE - DEPTH + prm.get("side_in", 0.015)) / 0.006) / dt))
    return psi, legs


def _carry_checks(env, pilot, legs, L_h, L_hk, prm, q_from):
    """The checks of the carry legs (the hand and key 3 cm off the door up and over, the hand hand_near on the
    way down and in), stepped on from q_from.  Returns (ok, records, joints after)."""
    chk = {}
    for name, leg in legs.items():
        near = name in ("down", "insert")
        ok, r, q_from = check_leg(env, pilot, leg, L_h if near else L_hk,
                                  hand_door=prm.get("hand_near", 0.003) if near else 0.03,
                                  hand_table=0.005, q_from=q_from,
                                  arm_clear=prm.get("insert_clear", 0.03) if name == "insert" else 0.03)
        chk[name] = r
        if not ok:
            return False, chk, q_from
    return True, chk, q_from


def _why(recs):
    """The failing legs of _rigid_plan's records, compactly."""
    return {k: [f"{n}:{','.join(r.get('why', []))}" for n, r in v.items() if r.get("why")] for k, v in recs.items()}


def _carry_legs(env, pilot, extra, prm, way):
    """The carry legs from the pitched hold as it is now (_carry_poses), the carry turning at the rate planned
    (extra carry_rate, deg/s) where pitch26 planned one."""
    if extra.get("carry_rate") is not None:
        prm = dict(prm, turn_rate=extra["carry_rate"])
    kp, R = key1_pose(env)
    Rw = quat_to_mat(pilot._wrist()[1])
    p_k, R_k = Rw.T @ (kp - pilot.grasp_now()), Rw.T @ R
    low = min(float(verts(p)[:, 2].min()) for p in parts(env).values())
    return _carry_poses(env, np.asarray(extra["pivot_p"]), quat_to_mat(np.asarray(pilot.last_q)), p_k, R_k, prm,
                        low, way)


BOW_STATIONS = (-0.012, -0.013, -0.011, -0.014, -0.010)


def drag22b(env, pilot, extra, prm):
    """drag19 as a free pull of post_drag (0.08 m) along key 1's tip direction, let go; where its blade is blocked,
    pinched by its bow instead (BOW_STATIONS)."""
    free = dict(prm, drag_free=prm.get("post_drag", 0.08), pull_min=-1.0)
    rec = yield from drag19(env, pilot, extra, free)
    if isinstance(rec, dict) and rec.get("fail") == "blade blocked":
        r2 = yield from drag19(env, pilot, extra, dict(free, drag_stations=BOW_STATIONS))
        if isinstance(r2, dict):
            r2["blade_blocked"] = True
        return r2
    return rec


def _virtual_wall(prm):
    p = np.array([*prm.get("vwall_xy", (0.34, -0.38)), TABLE_Z])
    n, t = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    return lambda env: (p.copy(), n.copy(), t.copy(), np.inf)


def _site_wall(xy, n):
    """A virtual face at xy (table height) with the normal n (horizontal)."""
    p, n = np.array([float(xy[0]), float(xy[1]), TABLE_Z]), unit(np.asarray(n, float))
    t = np.cross(UP, n)
    return lambda env: (p.copy(), n.copy(), t.copy(), np.inf)


def lay22(env, pilot, extra, prm):
    """carry19 against a face chosen by the hold: key 1 held face down against the front rail (its tip towards the
    door); face up against a virtual face in free table space (vwall_xy, its normal +x): its tip towards the robot, the
    chain laid out behind it towards +x."""
    kp, R = key1_pose(env)
    a = quat_to_mat(pilot._wrist()[1]) @ pilot.approach_w
    if float(a @ R[:, 2]) > 0:
        if prm.get("fd_site") is None:
            res = yield from carry19(env, pilot, extra, prm)
            return res
        # face down: at a virtual face in free table space, facing key 1's tip as held (no turn)
        v = unit(R[:, 0] - UP * float(R[:, 0] @ UP))
        res = yield from carry19(env, pilot, extra, dict(prm, along_fixed=0.0),
                                 wall_of=_site_wall(prm["fd_site"], -v))
        if isinstance(res, dict):
            res["far_site"] = True
        return res
    tols = prm.get("vface_yaw_tols", (0.0, 10.0, -10.0, 20.0, -20.0, 30.0, -30.0, 40.0, -40.0))
    res = yield from carry19(env, pilot, extra, dict(prm, along_fixed=0.0, yaw_tols=tols),
                             wall_of=_virtual_wall(prm))
    if isinstance(res, dict):
        res["virtual_face"] = True
    return res


# ── key 1 into the keyway ────────────────────────────────────────────────────────────────────────────────────────


WHO = ("key1", "key2", "key3", "fob", "ring")


def pair_forces(env):
    """The keychain's contact forces now (N), summed per pair of owners."""
    out = dict.fromkeys(("k2_ring", "k3_ring", "fob_ring", "k1_ring", "plug_k1", "door_k1", "door_chain",
                         "hand_k1", "hand_chain", "chain_chain"), 0.0)
    for pair, f, _ in contacts15(env, top=60, who=WHO):
        a, b = pair.split(" / ")
        s = {a, b}
        door = any(n.startswith("door:") for n in s)
        hand = any(n.startswith("hand:") for n in s)
        if s == {"key2", "ring"}:
            out["k2_ring"] += f
        elif s == {"key3", "ring"}:
            out["k3_ring"] += f
        elif s == {"fob", "ring"}:
            out["fob_ring"] += f
        elif s == {"key1", "ring"}:
            out["k1_ring"] += f
        elif "key1" in s and any(n.startswith("door:plug") for n in s):
            out["plug_k1"] += f
        elif "key1" in s and door:
            out["door_k1"] += f
        elif door:
            out["door_chain"] += f
        elif "key1" in s and hand:
            out["hand_k1"] += f
        elif hand:
            out["hand_chain"] += f
        elif s <= set(WHO):
            out["chain_chain"] += f
    return {k: round(v, 2) for k, v in out.items()}


def leaf_top(env, seat_p):
    """The door's points at the keyway's height (within 3 mm of the highest door point within 40 mm of the
    keyway): their x and y ranges along the keyway's lines (mm, relative to the seat)."""
    pts = []
    for link, _, _ in _door_geo(env):
        for g in link.geoms:
            pts.append(np1(g.get_verts()).reshape(-1, 3))
    P = np.concatenate(pts)
    near = P[(np.abs(P[:, 0] - seat_p[0]) < 0.04) & (np.abs(P[:, 1] - seat_p[1]) < 0.04)]
    if not len(near):
        return {}
    top = float(near[:, 2].max())
    T = P[P[:, 2] > top - 0.003]
    rx = T[np.abs(T[:, 1] - seat_p[1]) < 0.005][:, 0] - seat_p[0]
    ry = T[np.abs(T[:, 0] - seat_p[0]) < 0.003][:, 1] - seat_p[1]
    return {"top_z_mm": round(top * 1e3, 1),
            "x_mm": [round(float(rx.min()) * 1e3, 1), round(float(rx.max()) * 1e3, 1)] if len(rx) else None,
            "y_mm": [round(float(ry.min()) * 1e3, 1), round(float(ry.max()) * 1e3, 1)] if len(ry) else None}


def chain_low23(env):
    """Each hanging part's lowest point (mm) and its x, y there."""
    out = {}
    for t, e in (("key2", env.keychain["key2"].entity), ("key3", env.keychain["key3"].entity),
                 ("fob", env.keychain["fob"].entity), ("ring", env.ring.entity)):
        V = np.concatenate([np1(g.get_verts()).reshape(-1, 3) for g in e.geoms])
        i = int(V[:, 2].argmin())
        out[t] = np.round(V[i] * 1e3, 1).tolist()
    return out


def lean23(env, pilot, extra, prm):
    dt = env.control_dt
    DEPTH, ENTRY = 0.0255, prm.get("entry", 0.003)
    d_in = prm.get("side_in", 0.010)
    rec = {}
    if "pivot_p" not in extra:
        rec["fail"] = "no pitched hold"
        return rec
    L_h = local_pts(env, pilot)
    L_hk = np.concatenate([L_h, local_pts(env, pilot, key=True)])
    best = None
    for way in (0, 1):
        psi, legs = _carry_legs(env, pilot, extra, prm, way)
        ok, chk, _ = _carry_checks(env, pilot, legs, L_h, L_hk, prm, None)
        rec["check_%d" % round(math.degrees(psi))] = {k: v.get("why") for k, v in chk.items()}
        if ok and (best is None or min(r["margin7"] for r in chk.values()) > best[0]):
            best = (min(r["margin7"] for r in chk.values()), psi, legs)
    if best is None:
        rec["fail"] = "carry not clear"
        return rec
    _, psi, legs = best
    rec["psi_deg"] = round(math.degrees(psi), 1)
    g = pilot.grip_gap
    for name in ("up", "carry", "down"):
        for p, q in legs[name]:
            yield pilot.action(p, q, g)
    axis_p, up = (np1(x) for x in env.plug_axis())
    seat_p, seat_q = (np1(x) for x in env.seat_pose())
    R_seat = quat_to_mat(seat_q)
    tip_local = np.asarray(env.key_tip_local)
    gp0 = pilot.grasp_now()
    Rw0 = quat_to_mat(pilot._wrist()[1])
    k_in_hand0 = Rw0.T @ (key1_pose(env)[0] - gp0)

    def hand_for(h):
        kp_, R_ = key1_pose(env)
        Rw_ = quat_to_mat(pilot._wrist()[1])
        p_k, R_k = Rw_.T @ (kp_ - pilot.grasp_now()), Rw_.T @ R_
        Rw1 = R_seat @ R_k.T
        return seat_p + up * h - Rw1 @ p_k, Rw1

    def tip_error():
        kp_, R_ = key1_pose(env)
        r = kp_ + R_ @ tip_local - axis_p
        return r - up * float(r @ up), float(np1(env.key_out())[0])

    def slip_mm():
        kp_, _ = key1_pose(env)
        Rw_ = quat_to_mat(pilot._wrist()[1])
        return np.round((Rw_.T @ (kp_ - pilot.grasp_now()) - k_in_hand0) * 1e3, 2).tolist()

    def log(tag, k, h, extra_=None):
        e_lat, out = tip_error()

    rec["leaf_top"] = leaf_top(env, seat_p)
    rec["chain_low_at_carry"] = chain_low23(env)
    ABOVE = DEPTH + ENTRY + prm.get("above", 0.02)
    for _ in range(int(prm.get("t_wait", 0.6) / dt)):
        p1, R1 = hand_for(ABOVE)
        yield pilot.action(p1, mat_to_quat(R1), g)
    # the lean: off along lean_dir at ABOVE, down until the keychain touches the door, back over on the arc
    d = np.asarray(prm.get("lean_dir", [0.0, 1.0, 0.0]), float)
    d = unit(d - UP * float(d @ UP))
    D, L = prm.get("lean_d", 0.03), prm.get("lean_len", 0.045)
    h_lo = prm.get("lean_lo", DEPTH + 0.004)
    h_tip = DEPTH + prm.get("lean_tip", 0.0015)
    p1, R1 = hand_for(ABOVE)
    q1 = mat_to_quat(R1)
    off = segment(p1, q1, p1 + D * d, q1, int(prm.get("t_off", 1.5) / dt))
    p_lo = p1 + D * d - up * (ABOVE - h_lo)
    low = segment(p1 + D * d, q1, p_lo, q1, int(max(0.5, (ABOVE - h_lo) / prm.get("lean_rate", 0.006)) / dt))
    for name, leg in (("off", off), ("low", low)):
        ok, r, _ = check_leg(env, pilot, leg, L_h, hand_door=prm.get("hand_near", 0.003), hand_table=0.005)
        rec["check_" + name] = {"ok": bool(ok), "why": r.get("why"), "arm_door_mm": r.get("arm_door_mm")}
        if not ok:
            rec["fail"] = name + " not clear"
            return rec
        if name == "off":
            for k, (p, q) in enumerate(leg):
                yield pilot.action(p, q, g)
                if k % 5 == 0:
                    log("LO", k, ABOVE)
    h_touch, touch_k = h_lo, None
    for k, (p, q) in enumerate(low):
        yield pilot.action(p, q, g)
        pf = pair_forces(env)
        h_now = ABOVE - float((p1 + D * d - p) @ up)
        if k % 3 == 0:
            log("LW", k, h_now)
        if touch_k is None and pf["door_chain"] > prm.get("touch_n", 0.05):
            touch_k, h_touch = k, h_now
        if touch_k is not None and h_now <= h_touch - prm.get("touch_extra", 0.001):
            h_touch = h_now
            break
    rec["touch_out_mm"] = round(h_touch * 1e3, 2)
    rec["touched"] = touch_k is not None
    rec["chain_low_at_touch"] = chain_low23(env)
    th = math.asin(min(1.0, D / L))
    h_end = max(h_tip, h_touch - L * (1.0 - math.cos(th)))
    rec["sweep_end_out_mm"] = round(h_end * 1e3, 2)
    p_s0 = np.asarray(pilot.last_p, float)
    p_s1, R_s1 = hand_for(h_end)
    q_s1 = mat_to_quat(R_s1)
    n_sw = int(prm.get("t_sweep", 3.0) / dt)
    sweep = []
    dz0 = float((p_s0 - p_s1) @ up)
    for k in range(n_sw):
        b = th * smooth((k + 1) / n_sw)        # the keys' lean so far: their tops on the arc over their tips
        hor = D * (1.0 - math.sin(b) / math.sin(th))
        drop = dz0 * (1.0 - math.cos(b)) / (1.0 - math.cos(th))
        sweep.append((p_s1 + d * hor + up * (dz0 - drop), q_s1))
    ok, r, _ = check_leg(env, pilot, sweep, L_h, hand_door=prm.get("hand_near", 0.003), hand_table=0.005)
    rec["check_sweep"] = {"ok": bool(ok), "why": r.get("why"), "arm_door_mm": r.get("arm_door_mm")}
    if not ok:
        rec["fail"] = "sweep not clear"
        return rec
    for k, (p, q) in enumerate(sweep):
        yield pilot.action(p, q, g)
        if k % 3 == 0:
            log("SW", k, float((p - p_s1) @ up) + h_end)
    rec["chain_low_after_sweep"] = chain_low23(env)
    rec["slip_after_sweep_mm"] = slip_mm()
    # the alignment, from the sweep's end height, and the insertion to side_in deep
    trim = np.zeros(3)
    h_floor = min(DEPTH + ENTRY, h_end)
    h = h_end
    k = 0
    for k in range(int(prm.get("t_align", 5.0) / dt)):
        h = max(h_floor, h - 0.02 * dt)
        e_lat, out = tip_error()
        trim += prm.get("ki", 0.4) * ((h - out) * up - e_lat)
        p2, R2 = hand_for(h)
        yield pilot.action(p2 + trim, mat_to_quat(R2), g)
        if k % 3 == 0:
            log("AL", k, h, np.round(trim * 1e3, 2).tolist())
        if np.linalg.norm(e_lat) < prm.get("align_tol", 0.0001) and abs(out - h) < 5e-4 and h <= h_floor + 1e-6:
            break
    rec["align_err_mm"] = round(float(np.linalg.norm(tip_error()[0])) * 1e3, 3)
    rec["align_t"] = round(k * dt, 2)
    side = [v - up * float(v @ up) for v in np.eye(3) if abs(float(v @ up)) < 0.9]
    h_cmd, fmax, worst = h, 0.0, {}
    for k in range(int(prm.get("t_insert", 8.0) / dt)):
        e_lat, out = tip_error()
        if out < DEPTH - d_in:
            break
        h_cmd = max(h_cmd - prm.get("rate", 0.006) * dt, out - prm.get("lead", 0.0015))
        trim -= 0.5 * prm.get("ki", 0.4) * e_lat
        p2, R2 = hand_for(h_cmd)
        yield pilot.action(p2 + trim, mat_to_quat(R2), g)
        pilot.give(side, gain=2e-5, limit=0.002)
        fmax = max(fmax, float(np.linalg.norm(pilot.hand_force())))
        pf = pair_forces(env)
        for kk, v in pf.items():
            worst[kk] = max(worst.get(kk, 0.0), v)
        if k % 2 == 0:
            log("IN", k, h_cmd, np.round(trim * 1e3, 2).tolist())
    e_lat, out = tip_error()
    rec.update({"in_out_mm": round(out * 1e3, 2), "in_lat_mm": round(float(np.linalg.norm(e_lat)) * 1e3, 2),
                "in_fmax": round(fmax, 1), "in_worst_pairs": {k: round(v, 2) for k, v in worst.items()},
                "slip_after_insert_mm": slip_mm()})
    if out > DEPTH - d_in + 0.001:
        rec["fail"] = "not in: out %.1f mm" % (out * 1e3)
        return rec
    # let go: open, back off along the approach, rise
    p, q = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    a = quat_to_mat(q) @ pilot.approach_w
    pilot._c03_release = True
    g_open = float(pilot.gap_now()) + 2 * prm.get("side_open", 0.004)
    for _ in range(int(0.4 / dt)):
        yield pilot.action(p, q, g_open)
    back = p - a * prm.get("side_back", 0.04)
    rise = back + UP * 0.03
    legs2 = {"back": segment(p, q, back, q, int(1.0 / dt)), "rise": segment(back, q, rise, q, int(0.6 / dt))}
    q_from = None
    for name, leg in legs2.items():
        ok, r, q_from = check_leg(env, pilot, leg, L_h, hand_door=0.003, hand_table=0.005, q_from=q_from)
        rec["check_" + name] = {"ok": bool(ok), "why": r.get("why")}
        if not ok:
            rec["fail"] = name + " not clear"
            return rec
    for leg in legs2.values():
        for pp, qq in leg:
            yield pilot.action(pp, qq, g_open)
    for _ in range(int(0.8 / dt)):
        yield pilot.action(rise, q, g_open)
    kp, R = key1_pose(env)
    rec.update({"out_mm": round(float(np1(env.key_out())[0]) * 1e3, 2),
                "tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(R[:, 0] @ -up))))), 2),
                "peak": round(float(np1(env._peak_force)[0]), 2), "peak_raw": round(float(np1(env._peak_raw)[0]), 2),
                "pairs_after_release": pair_forces(env), "chain_low_after_release": chain_low23(env)})
    if rec["out_mm"] > (DEPTH - d_in) * 1e3 + 3.0:
        rec["fail"] = "key 1 not left in the keyway"
    return rec


# ── the key turned ───────────────────────────────────────────────────────────────────────────────────────────────


def closed_pts(env, pilot, gap):
    """The hand's collision points in the grasp frame with the fingers at gap (each finger link moved along the
    closing axis by half the gap's change, the side from the link's place)."""
    gp = pilot.grasp_now()
    Rw = quat_to_mat(pilot._wrist()[1])
    g_now, c_loc = pilot.gap_now(), pilot.closing_w
    pts = []
    for link in env.robot.hand_ent.links:
        if not link.geoms:
            continue
        P = (np.concatenate([np1(g.get_verts()).reshape(-1, 3) for g in link.geoms]) - gp) @ Rw
        s = float(np.mean(P @ c_loc))
        if ("left" in link.name or "right" in link.name) and abs(s) > 0.002:
            P = P + np.sign(s) * c_loc * 0.5 * (gap - g_now)
        pts.append(P)
    return np.concatenate(pts)


def orbit(p0, q0, axis_p, up, th):
    """p0, q0 turned about the plug axis by th (rad, clockwise from above for th > 0)."""
    Rt = axis_angle(up, -th)
    a = axis_p + up * float((p0 - axis_p) @ up)
    return a + Rt @ (p0 - a), quat_mul(mat_to_quat(Rt), q0)


def push25(env, pilot, extra, prm):
    """Key 1 standing home in the keyway, let go (lean23): turned by a push instead of a re-pinch.  Up pu_rise, the
    fingers closed to pu_gap in the air, over to a hover turning the hand to point down with its closing axis along the
    bow's width, down beside the bow on its chain-free side (away from the other parts' centroid): the fingertips pu_h
    over the leaf top, the hand pu_clr off the bow's face, pu_y off the axis along the bow's width on the side that
    turns key 1 clockwise from above (the hand's reach towards the bow over its points that can meet the bow: no higher
    than key 1's top + pu_over).  Every leg checked first (check_leg: the controller's IK, the arm links and the hand
    off the door and the table).  Then the hand orbits the plug axis clockwise from above at up to pu_rate, free up to
    pu_free before the first touch and after it never more than pu_lead ahead of the plug, held while the hand bears
    more than pu_f, until the deadbolt clears the jamb or pu_t; back off the bow pu_back, up pu_up."""
    dt = env.control_dt
    rec = {}
    axis_p, up = (np1(x) for x in env.plug_axis())
    seat_p, _ = (np1(x) for x in env.seat_pose())
    top_z = leaf_top(env, seat_p).get("top_z_mm", 45.4) * 1e-3
    kp, R = key1_pose(env)
    y_h = unit(R[:, 1] - up * float(R[:, 1] @ up))
    z_h = unit(np.cross(up, y_h))
    cen = np.concatenate([verts(env.keychain[t]) for t in ("key2", "key3", "fob")]).mean(0)
    side = -1.0 if float((cen - axis_p) @ z_h) > 0 else 1.0
    if prm.get("pu_side_flip"):
        side = -side                     # the push from the chain's side
    g_c = prm.get("pu_gap", 0.001)
    k_top = float(verts(env.keychain["key1"])[:, 2].max()) - top_z      # key 1's top over the leaf top
    rec["key1_top_mm"] = round(k_top * 1e3, 1)
    if abs(float(np1(env.key_out())[0])) > 0.001 or max(pilot.pad_forces()) > 0.5:
        rec["fail"] = "key 1 not standing home, let go"
        rec["key_out_mm"] = round(float(np1(env.key_out())[0]) * 1e3, 2)
        rec["pads"] = [round(f, 2) for f in pilot.pad_forces()]
        return rec
    Lc = closed_pts(env, pilot, g_c)
    L_now = local_pts(env, pilot)
    opts = []
    for sgn in (1.0, -1.0):
        q = pilot.quat_for(-up, sgn * y_h)
        Rq = quat_to_mat(q)
        # how far the hand reaches towards the bow from the grasp point, over its points no higher than key 1's
        # top (+ pu_over) with the fingertips pu_h over the leaf top: the parts that can meet the bow (the hand's
        # housing, wider, passes over it)
        Wl = Lc @ Rq.T
        low = (Wl[:, 2] - Wl[:, 2].min()) <= (k_top - prm.get("pu_h", 0.008) + prm.get("pu_over", 0.002))
        reach = float((Wl[low] @ (-side * z_h)).max())
        py = prm.get("pu_y", 0.006)
        py = py if float(np.cross(y_h * py, -side * z_h) @ up) <= 0 else -py
        gp0 = axis_p + side * z_h * (0.00125 + prm.get("pu_clr", 0.0015) + reach) + y_h * py
        gp0[2] = top_z + prm.get("pu_h", 0.008) + pilot.tip_reach
        hover = gp0 + up * prm.get("pu_hover", 0.04)
        p_now, q_now = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
        hi = p_now + up * prm.get("pu_rise", 0.15)
        hi2 = hover + up * max(0.0, float((hi - hover) @ up))
        n_push = int(prm.get("pu_deg", 95.0) / prm.get("pu_rate", 20.0) / dt)
        legs = {"rise": segment(p_now, q_now, hi, q_now, int(prm.get("pu_rise_s", 2.0) / dt)),
                "over": segment(hi, q_now, hi2, q, int(prm.get("pu_turn_s", 8.0) / dt)),
                "lower": segment(hi2, q, hover, q, int(max(0.6, float(np.linalg.norm(hi2 - hover)) / 0.04) / dt)),
                "down": segment(hover, q, gp0, q, int(prm.get("pu_hover", 0.04) / 0.01 / dt)),
                "push": [orbit(gp0, q, axis_p, up, math.radians(prm.get("pu_deg", 95.0)) * (k + 1) / n_push)
                         for k in range(n_push)]}
        q_from, okall, rr = None, True, {}
        for name in ("rise", "over", "lower", "down", "push"):
            ok, r, q_from = check_leg(env, pilot, legs[name], L_now if name == "rise" else Lc,
                                      hand_door=0.003 if name in ("down", "push") else 0.01,
                                      hand_table=0.005, q_from=q_from)
            rr[name] = r
            okall = okall and ok
        opts.append((okall, sgn, q, gp0, hover, hi, legs, rr, py, reach))
    rec["opts"] = [{"ok": o[0], "sgn": o[1], "chk": o[7]} for o in opts]
    good = [o for o in opts if o[0]]
    if not good:
        rec["fail"] = "push not clear"
        return rec
    _, sgn, q, gp0, hover, hi, legs, _, py, reach_used = good[0]
    rec.update({"sgn": sgn, "side": side, "py_mm": round(py * 1e3, 1), "reach_mm": round(reach_used * 1e3, 1)})
    g0 = pilot.gap_now()
    for p, qq in legs["rise"]:
        yield pilot.action(p, qq, g0)
    n = int(0.8 / dt)
    for k in range(n):
        yield pilot.action(legs["rise"][-1][0], legs["rise"][-1][1], g0 + (g_c - g0) * smooth((k + 1) / n))
    for name in ("over", "lower"):
        for p, qq in legs[name]:
            yield pilot.action(p, qq, g_c)
    ok, at = yield from guarded(pilot, hover, gp0, q, g_c, 0.01, prm.get("f_guard", 3.0))
    rec["down_ok"] = ok
    if not ok:
        rec["fail"] = "touched on the way down"
        rec["stop_h_mm"] = round((float(at[2]) - pilot.tip_reach - top_z) * 1e3, 1)
        return rec
    jamb = env.lp["jamb_clear_mm"] * 1e-3 + 0.0003

    def plug():
        return float(np1(env.plug_turn())[0])

    def hand_deg():
        """The hand's turn about the plug axis from gp0 (rad, clockwise from above), as measured."""
        r0, r1 = gp0 - axis_p, pilot.grasp_now() - axis_p
        return math.atan2(-float(np.cross(r0, r1) @ up), float(r0[:2] @ r1[:2]))

    th_cmd, k, fmax, f_first, ins, off0 = 0.0, 0, 0.0, None, [], 0.0
    r_orb = float(np.linalg.norm((gp0 - axis_p) - up * float((gp0 - axis_p) @ up)))
    rate, lead = math.radians(prm.get("pu_rate", 20.0)), math.radians(prm.get("pu_lead", 20.0))
    while float(np1(env.deadbolt_retraction())[0]) < jamb and k < int(prm.get("pu_t", 12.0) / dt):
        k += 1
        f = float(np.linalg.norm(pilot.hand_force()))
        fmax = max(fmax, f)
        if f_first is None and f > 0.5:
            f_first = round(math.degrees(th_cmd), 1)
            if prm.get("pu_lead_rel"):
                # the hand's angle ahead of the plug where it first meets the bow (its free orbit to the bow's
                # edge): the lead is counted from there
                off0 = max(0.0, hand_deg() - plug())
                rec["contact_off_deg"] = round(math.degrees(off0), 1)
        if f < prm.get("pu_f", 8.0):
            # free up to pu_free before the first touch, then never more than pu_lead ahead of the plug (beyond the
            # first touch's offset, pu_lead_rel)
            cap = plug() + off0 + lead if f_first is not None else math.radians(prm.get("pu_free", 40.0))
            th_cmd = min(th_cmd + rate * smooth(min(1.0, k * dt / 0.6)) * dt, max(th_cmd, cap))
        p, qq = orbit(gp0, q, axis_p, up, th_cmd)
        # the command leads the hand round the orbit while the bow holds it back: pathguard allows that chord
        # (and pu_allow more) on top of its lost-path limit
        pilot._c03_lag_allow = r_orb * 2.0 * abs(math.sin(0.5 * (th_cmd - hand_deg()))) + prm.get("pu_allow", 0.005)
        yield pilot.action(p, qq, g_c)
        ins.append(bool(np1(env.key_inserted())[0]))
    pilot._c03_lag_allow = 0.0
    rec.update({"plug_deg": round(math.degrees(plug()), 1), "cmd_deg": round(math.degrees(th_cmd), 1),
                "bolt_mm": round(float(np1(env.deadbolt_retraction())[0]) * 1e3, 2),
                "unlocked_by_key": bool(np1(env._unlocked_by_key)[0]), "t_push": round(k * dt, 2),
                "fmax": round(fmax, 2), "contact_at_deg": f_first,
                "inserted_frac": round(sum(ins) / max(1, len(ins)), 2)})
    # off the bow, then up
    p, qq = orbit(gp0, q, axis_p, up, th_cmd)
    away = axis_angle(up, -th_cmd) @ (side * z_h)
    p1 = p + away * prm.get("pu_back", 0.006)
    yield from st16_go(pilot, p, p1, qq, g_c, 0.6)
    p2 = p1 + up * prm.get("pu_up", 0.06)
    yield from st16_go(pilot, p1, p2, qq, g_c, 1.0)
    if not rec["unlocked_by_key"]:
        rec["fail"] = "not unlocked"
    return rec


def st16_go(pilot, p0, p1, q, gap, seconds):
    n = max(1, int(seconds / pilot.env.control_dt))
    for k in range(n):
        yield pilot.action(np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * smooth((k + 1) / n), q, gap)


# ── the back half: the lay, the relay, the drag and bow pinch, the pitch ─────────────────────────────────────────


def _pilot_state(pilot):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in vars(pilot).items()
            if isinstance(v, (np.ndarray, float, int)) and not isinstance(v, bool)}


def dry_carry19(env, pilot, extra, prm, wall_of):
    """carry19 planned without stepping: ("clear", its legs) once its carry and slant checks pass, else
    ("fail", its record)."""
    global _legs_ok
    saved = _pilot_state(pilot)
    calls = []
    orig = _legs_ok

    def rec_ok(env_, legs, *a, **k):
        ok = orig(env_, legs, *a, **k)
        calls.append((list(legs.keys()), bool(ok), legs))
        return ok
    _legs_ok = rec_ok
    out = ("fail", None)
    try:
        gen = carry19(env, pilot, extra, prm, wall_of=wall_of)
        try:
            next(gen)
            while True:
                hit = [legs for names, ok, legs in calls if ok and "slant" in names]
                if hit:
                    out = ("clear", hit[0])
                    break
                gen.send(None)
        except StopIteration as e:
            out = ("fail", e.value)
        gen.close()
    finally:
        _legs_ok = orig
        for k, v in saved.items():
            setattr(pilot, k, v)
    return out


def _rise26(env, pilot, extra, prm):
    """After the low hand-off (hold_s: key 1 lifted only until the chain hanging from it clears what lies under it by
    hold_clear): key 1 raised straight up until that chain, carried level to each lay site (fd_sites, end_xy), clears
    what lies under the way there by hold_clear as well (chain_low with its boxes, the hanging set shifted along the
    way), the grasp point at most lay_rise_top over the table; the leg checked first (check16, check_leg).  Returns (its
    record, whether it rose)."""
    if not extra.get("lifted") or not prm.get("lay_rise", True):
        return {}, False
    dt = env.control_dt
    clear = prm.get("hold_clear", prm.get("hang_clear", 0.010))
    boxes = _fixed_boxes(env)
    kp, _ = key1_pose(env)
    sites = [np.asarray(s, float) for s in prm.get("fd_sites", [prm["fd_site"]] if prm.get("fd_site") else [])]
    sites += [np.asarray(prm["end_xy"], float)] if prm.get("end_xy") is not None else []
    need = 0.0
    for s in sites:
        d = s[:2] - kp[:2]
        for f in np.linspace(0.0, 1.0, 11):
            need = max(need, clear - chain_low(env, "key1", boxes, shift=f * d))
    p0, q0 = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    dz = min(need, max(0.0, TABLE_Z + prm.get("lay_rise_top", 0.15) - float(p0[2])))
    rec = {"rise_need_mm": round(need * 1e3, 1), "rise_mm": round(dz * 1e3, 1)}
    if dz < 0.001:
        return rec, False
    leg = segment(p0, q0, p0 + UP * dz, q0, max(2, int(dz / prm.get("v_lift", 0.04) / dt)))
    L_h = local_pts(env, pilot)
    c = check16(env, leg, L_h, prm.get("tip_clear", 0.0008), prm.get("door_clear", 0.002))
    ok, r, _ = check_leg(env, pilot, leg, L_h, hand_door=0.002, hand_table=0.0005)
    if not (c["ok"] and ok):
        rec.update({"fail": "the rise over the way to the lay is not clear", "check16": c, "check_leg": r})
        return rec, False
    F = extra.get("carry_n", prm.get("carry_n", 8.0))
    for p, q in leg:
        yield pilot.action(p, q, servo_gap(pilot, F))
    for _ in range(int(prm.get("t_still", 0.8) / dt)):
        yield pilot.action(p0 + UP * dz, q0, servo_gap(pilot, F))
    extra["p_up"] = p0 + UP * dz
    rec["clear_after_mm"] = round(chain_low(env, "key1", boxes) * 1e3, 1)
    return rec, True


def lay26(env, pilot, extra, prm):
    """lay22, the face-down lay at the first of fd_sites x lay_leads that clears (dry runs), else lay22's; after
    a low hand-off raised first (_rise26) and then carried level to over the drop point (carry19's carry_level)."""
    rise, rose = yield from _rise26(env, pilot, extra, prm)
    if rise.get("fail"):
        return rise
    if rose:
        prm = dict(prm, carry_level=True)
    res = yield from _lay26(env, pilot, extra, prm)
    if isinstance(res, dict) and rise:
        res["rise"] = rise
    return res


def _lay26(env, pilot, extra, prm):
    kp, R = key1_pose(env)
    a = quat_to_mat(pilot._wrist()[1]) @ pilot.approach_w
    if float(a @ R[:, 2]) <= 0 or prm.get("fd_site") is None:
        res = yield from lay22(env, pilot, extra, prm)
        return res
    v = unit(R[:, 0] - UP * float(R[:, 0] @ UP))
    sites = prm.get("fd_sites", [prm["fd_site"]])
    leads = prm.get("lay_leads", (0, 30, -30, 45, -45, 60, -60, 90, -90))
    L_h = local_pts(env, pilot)
    tried, pick = [], None
    for site in sites:
        for th in leads:
            p = dict(prm, along_fixed=0.0, lead_angles=[th])
            kind, got = dry_carry19(env, pilot, extra, p, _site_wall(site, -v))
            row = [list(site), th, kind]
            if kind == "clear":
                q_f, ok = None, True
                for name in ("carry", "slant", "tail"):
                    if name in got:
                        ok, r, q_f = check_leg(env, pilot, got[name], L_h, hand_door=0.002,
                                               hand_table=0.0005, q_from=q_f)
                        if not ok:
                            row.append(name + ":" + ",".join(r.get("why", [])))
                            break
                if ok:
                    pick = (site, th)
            elif isinstance(got, dict):
                row.append(got.get("fail"))
            tried.append(row)
            if pick:
                break
        if pick:
            break
    if pick is None:
        return {"fail": "no face-down lay clears", "tried": tried}
    site, th = pick
    res = yield from carry19(env, pilot, extra, dict(prm, along_fixed=0.0, lead_angles=[th]),
                             wall_of=_site_wall(site, -v))
    if isinstance(res, dict):
        res.update({"far_site": True, "site": list(site), "lead_pick": th, "tried": tried})
    return res


def _n_s(env):
    _, seat_q = (np1(x) for x in env.seat_pose())
    R_seat = quat_to_mat(seat_q)
    return unit(R_seat[:, 2] - UP * float(R_seat[:, 2] @ UP))


def _slower30(rate, r):
    """The turn rate (deg/s) that brings a leg failing only on its joint speed (check_leg's record r) under DQ_MAX with
    a tenth to spare, or None for a leg failing on anything else: the joint step scales with the turn's rate along the
    same path."""
    if r.get("why") != ["joint_speed"] or not DQ_MAX:
        return None
    return rate * DQ_MAX / max(float(r["dq_max"]), 1e-6) / 1.1


def rigid_plan26(env, pilot, kp, R, xp, p0, q0, L_h, L_k, prm, q_from=None, face_down=False):
    """The pitch and the carry from the bow pinch (p0, q0) on key 1 (kp, R) pinched at xp, planned rigid (key 1 turning
    with the hand): for each lift of pitch_lifts and each yaw (_pitch_legs), the lift, yaw and pitch legs checked on the
    controller's IK in turn from q_from (check_leg), then the carry to the lock either way round (_carry_poses,
    _carry_checks); the first lift and yaw that clear, with the carry way of the larger joint-7 margin.  The pitch's tip
    is sent to -n_s for a face-down hold (face_down); a yaw, pitch or carry leg failing only on its joint speed is tried
    again slower (_slower30), at most retime_tries times; the carry's turn rate goes to the plan (carry_rate) for lean23
    to carry as checked.  Returns (the plan or None, the legs' records)."""
    dt = env.control_dt
    n_t = -_n_s(env) if face_down else _n_s(env)
    Rw0 = quat_to_mat(q0)
    p_k, R_k = Rw0.T @ (kp - p0), Rw0.T @ R
    L_hk = np.concatenate([L_h, L_k])
    low = min(float(verts(p)[:, 2].min()) for p in parts(env).values())
    best, recs = None, {}
    rate0, n_re = prm.get("turn_rate", 25.0), int(prm.get("retime_tries", 2))
    cands = [(dz, c) for dz in prm.get("pitch_lifts", (prm.get("pitch_lift", 0.07),))
             for c in _pitch_legs(kp, R, xp, p0, q0, n_t, dict(prm, pitch_lift=dz), dt)]
    for dz, (psi, ang, lift, yaw, pitch) in cands:
        if best is not None:
            break
        chk, ok, q_f = {}, True, q_from
        legs3 = {"lift": lift, "yaw": yaw, "pitch": pitch}
        for name in ("lift", "yaw", "pitch"):
            ht, hd = (-0.001, prm.get("lift_hand_door", 0.01)) if name == "lift" else (0.005, 0.03)
            rate = rate0
            for k in range(n_re + 1):
                ok, r, q_n = check_leg(env, pilot, legs3[name], L_hk, hand_table=ht, hand_door=hd, q_from=q_f,
                                       lag_max=prm.get("pitch_lag", 0.004) if name == "pitch" else 0.004)
                rate = None if (ok or name == "lift" or k == n_re) else _slower30(rate, r)
                if rate is None:
                    break
                alt = [c for c in _pitch_legs(kp, R, xp, p0, q0, n_t, dict(prm, pitch_lift=dz, turn_rate=rate),
                                              dt) if abs(c[0] - psi) < 1e-9][0]
                legs3[name] = alt[3] if name == "yaw" else alt[4]
            chk[name], q_f = r, q_n
            if not ok:
                break
        key = "%d@%d" % (round(math.degrees(psi)), round(dz * 1e3))
        recs[key] = chk
        if not ok:
            continue
        p3, q3 = legs3["pitch"][-1]
        for way in (0, 1):
            rate = rate0
            for k in range(n_re + 1):
                psi_c, legs = _carry_poses(env, np.asarray(p3), quat_to_mat(np.asarray(q3)), p_k, R_k,
                                           dict(prm, turn_rate=rate), low, way)
                ok_c, chk_c, _ = _carry_checks(env, pilot, legs, L_h, L_hk, prm, q_f)
                bad = [r for r in chk_c.values() if not r.get("ok")]
                if ok_c or k == n_re or "carry" not in chk_c or chk_c["carry"].get("ok"):
                    break
                rate = _slower30(rate, bad[0])
                if rate is None:
                    break
            recs[key + "/carry%d" % round(math.degrees(psi_c))] = chk_c
            if ok_c:
                m7 = min(r["margin7"] for r in list(chk.values()) + list(chk_c.values()))
                if best is None or m7 > best["m7"]:
                    best = {"psi": psi, "ang": ang, "lift": legs3["lift"], "yaw": legs3["yaw"],
                            "pitch": legs3["pitch"], "way": way, "m7": m7, "lift_m": dz, "carry_rate": rate}
    return best, recs


def _bow_pick26(prm):
    """bow21's test of a bow pinch (pick(env, pilot, gp, q, sol, xp, hover)): the controller's IK stepped from the hover
    down to the pinch, then rigid_plan26's plan from there (the pitch to the mirrored side for a key lying face down).
    Returns (the plan's m7, its record), or (None, why) where no plan clears."""
    def pick(env, pilot, gp, q, sol, xp, hover):
        ik = ctrl_ik(env)
        qf = ik.start()
        qf[ik.idx[:7]] = np.asarray(sol, float)
        qf, _, _ = ik.run(pilot, qf, [(g, quat_to_mat(qq)) for g, qq in segment(hover, q, gp, q, 20)])
        kp, R = key1_pose(env)
        gp, q = np.asarray(gp, float), np.asarray(q, float)
        L_k = (verts(env.key) - gp) @ quat_to_mat(q)
        fd = bool(prm.get("d_mirror")) and float(R[2, 2]) < 0
        # the bow's plan asks the insert for bow_insert_clear (the arm off the door: room for key 1 turning a
        # degree or so in the pinch on the pitch: on seed 7 30.7 mm planned, 26.2 mm after it); pitch26 and lean23 30 mm
        plan, recs = rigid_plan26(env, pilot, kp, R, xp, gp, q, local_pts(env, pilot), L_k,
                                  dict(prm, insert_clear=prm.get("bow_insert_clear", 0.03)), q_from=qf, face_down=fd)
        if plan is None:
            return None, _why(recs)
        return plan["m7"], {"m7": plan["m7"], "yaw_deg": round(math.degrees(plan["psi"]), 1), "way": plan["way"],
                            "q7_pinch": round(float(qf[ik.idx[6]]), 2), "mirrored": fd}
    return pick


_BOW_NOT_HERE = ("no bow sign clears the path after it", "no IK over the bow", "bow blocked at every opening")


def bow26(env, pilot, extra, prm):
    """bow21 with the hand's sign chosen by rigid_plan26's path after the pinch, tried at every bow station and opening
    that comes down free (the smallest opening first, then a station whose closing sweep meets no other part, then one
    whose neighbours within bow_near meet none either, then the station nearest x_pref) until one's path after the pinch
    clears: bow21 alone takes the first free one and fails there if neither sign's path clears (seed 7: the ring over
    the bow left only -7 mm free at 3 mm open).  A last descent that meets something (the ring's wire over the bow)
    moves on to the next station, at most bow_descents descents.  The path after the pinch depends on the station and
    the hand's sign, not on the opening: each is planned once per descent, and at most bow_plan_stations stations
    are."""
    pick0, memo = _bow_pick26(prm), {}

    def pick(env_, pilot_, gp, q, sol, xp, hover):
        key = (round(float(xp), 4), tuple(np.round(np.asarray(q, float), 3)))
        if key not in memo:
            done = {k[0] for k in memo}
            if key[0] not in done and len(done) >= int(prm.get("bow_plan_stations", 3)):
                memo[key] = (None, {"skip": "bow_plan_stations"})
            else:
                memo[key] = pick0(env_, pilot_, gp, q, sol, xp, hover)
        return memo[key]

    stations = prm.get("stations", (-0.014, -0.013, -0.012, -0.011, -0.010, -0.009, -0.008))
    plans = plan_blade(env, stations=stations, dz=prm.get("dz", 0.0005))
    cands = []
    for o in prm.get("opens", (OPEN_CLEAR, OPEN_CLEAR + 0.003, OPEN_CLEAR + 0.006, OPEN_CLEAR + 0.009)):
        hits = bow_hits_open(env, plans, o)

        def near(x, hits=hits):
            # the other parts' points at the stations within bow_near of x (seed 7: the station next to one whose
            # sweep held the ring's wire met it on the way down, and the push laid the ring over the bow)
            return sum(r["land"] + r["trap"] + r["swept"] for y, r in hits.items()
                       if 0 < abs(y - x) <= prm.get("bow_near", 0.0021))
        cands += [(o, xp) for xp in sorted((x for x, r in hits.items() if r["land"] == 0 and r["trap"] == 0),
                                           key=lambda x: (hits[x]["swept"] > 0, near(x) > 0,
                                                          abs(x - prm.get("x_pref", -0.0135))))]
    tried, res, n_down = [], {"fail": "bow blocked at every opening"}, 0
    for o, xp in cands:
        gen = bow21(env, pilot, extra, dict(prm, bow_pick=pick, opens=[o], stations=[xp]))
        try:
            first = next(gen)
        except StopIteration as e:
            res = e.value
            tried.append([round(o * 1e3, 1), round(xp * 1e3, 1), res.get("fail") if isinstance(res, dict) else None])
            if isinstance(res, dict) and res.get("fail") in _BOW_NOT_HERE:
                continue
            break
        yield first
        res = yield from gen
        n_down += 1
        memo.clear()
        tried.append([round(o * 1e3, 1), round(xp * 1e3, 1), res.get("fail") if isinstance(res, dict) else None])
        if not (isinstance(res, dict) and res.get("fail") == "the last descent met something"
                and n_down < int(prm.get("bow_descents", 2))):
            break
    if isinstance(res, dict):
        res["bow_tried"] = tried
    return res


def pitch26(env, pilot, extra, prm):
    """Key 1, held by its bow, lifted, turned about the vertical and pitched tip down to the keyway's orientation
    (rigid_plan26); a face-down hold (d_mirror) is pitched to the mirrored side."""
    dt = env.control_dt
    kp, R = key1_pose(env)
    Rw = quat_to_mat(pilot._wrist()[1])
    a = Rw @ pilot.approach_w
    rec = {"a_zk": round(float(a @ R[:, 2]), 3)}
    fd = float(a @ R[:, 2]) > 0.5
    if fd and not prm.get("d_mirror"):
        rec["fail"] = "key 1 not face up in the hand"
        return rec
    if not fd and float(a @ R[:, 2]) > -0.5:
        rec["fail"] = "key 1 on its edge in the hand"
        return rec
    rec["mirrored"] = fd
    F = prm.get("pitch_n", 10.0)
    p0, q0 = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    f0 = max(1.0, min(pilot.pad_forces()))
    n = int(0.6 / dt)
    for k in range(n):
        yield pilot.action(p0, q0, servo_gap(pilot, f0 + (F - f0) * smooth((k + 1) / n)))
    for _ in range(int(0.3 / dt)):
        yield pilot.action(p0, q0, servo_gap(pilot, F))
    g_hold = servo_gap(pilot, F)
    rec["pads_sq"] = [round(f, 2) for f in pilot.pad_forces()]
    kp, R = key1_pose(env)
    xp = pinch_x(env, pilot)
    xp = float((R.T @ (pilot.grasp_now() - kp))[0]) if xp is None else float(xp)
    _, seat_q = (np1(x) for x in env.seat_pose())
    R_seat = quat_to_mat(seat_q)
    plan, recs = rigid_plan26(env, pilot, kp, R, xp, p0, q0, local_pts(env, pilot),
                              local_pts(env, pilot, key=True), prm, face_down=fd)
    if plan is None:
        rec.update({"fail": "no pitch plan clears", "why": _why(recs)})
        return rec
    rec.update({"x_pinch_mm": round(xp * 1e3, 1), "yaw_deg": round(math.degrees(plan["psi"]), 1),
                "pitch_deg": round(math.degrees(plan["ang"]), 1), "carry_way": plan["way"],
                "m7": round(plan["m7"], 3), "lift_mm": round(plan["lift_m"] * 1e3)})
    for leg in (plan["lift"], plan["yaw"], plan["pitch"]):
        for p, q in leg:
            yield pilot.action(p, q, g_hold)
    p3, q3 = plan["pitch"][-1]
    for _ in range(int(prm.get("pitch_hold", 1.0) / dt)):
        yield pilot.action(p3, q3, g_hold)
    kp, R = key1_pose(env)
    rec.update({"x_vs_down_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(R[:, 0] @ -UP))))), 1),
                "z_vs_seat": round(float(R[:, 2] @ R_seat[:, 2]), 3),
                "pads_end": [round(f, 2) for f in pilot.pad_forces()]})
    pilot.grip_gap = g_hold
    extra.update({"q_key": np.asarray(q3, float), "pivot_p": np.asarray(p3, float), "pitched": True,
                  "carry_way": plan["way"], "carry_rate": plan["carry_rate"]})
    return rec


_DRAG_NOT_HERE = ("pull not clear", "turn not clear", "rise not clear", "the turn leaves joint 7's range",
                  "key 1 too far off the face's normal", "no IK over the blade")


def drag26b(env, pilot, extra, prm):
    """drag22b with its free pull turned about the pinch where the straight one fails before it moves (seed 0
    after the relay: key 1's tip at the door, the pull blocked): drag_free_turns (deg) in turn, the first that
    clears; where none does and key 1's bow already comes down free at some opening, left out (bow26 then pinches
    it as it lies)."""
    tried, res = [], None
    for th in prm.get("drag_free_turns", (0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0)):
        p = dict(prm, drag_free_turn=th, drag_turn_max=max(prm.get("drag_turn_max", 30.0), abs(th) + 1.0))
        gen = drag22b(env, pilot, extra, p)
        try:
            first = next(gen)
        except StopIteration as e:
            res = e.value
            tried.append([th, res.get("fail") if isinstance(res, dict) else None])
            if isinstance(res, dict) and res.get("fail") in _DRAG_NOT_HERE:
                continue
            break
        yield first
        res = yield from gen
        if isinstance(res, dict):
            res.update({"drag_turn_deg": th, "drag_tried": tried})
        return res
    if not (isinstance(res, dict) and res.get("fail")):
        return res
    res["drag_tried"] = tried
    plans = plan_blade(env, stations=prm.get("stations", (-0.014, -0.013, -0.012, -0.011, -0.010)),
                       dz=prm.get("dz", 0.0005))
    for o in prm.get("opens", (OPEN_CLEAR, OPEN_CLEAR + 0.003, OPEN_CLEAR + 0.006, OPEN_CLEAR + 0.009)):
        hits = bow_hits_open(env, plans, o)
        if any(r["land"] == 0 and r["trap"] == 0 for r in hits.values()):
            return {"skip": "the drag fails before it moves (%s); the bow comes down free" % res["fail"],
                    "drag": res, "bow_open_mm": round(o * 1e3, 1)}
    return res


_REDRAG = ("bow blocked at every opening", "the last descent met something")


def dbow26(env, pilot, extra, prm):
    """drag26b then bow26; where bow26 finds the bow blocked (the ring over it, or a last descent that met it), key 1
    dragged again (drag26b's first pull that clears) and bow26 tried again, at most redrag_n more times (seed 6
    face down: the ring lay over the whole bow after the first drag)."""
    rounds = []

    def brief(r):
        if not isinstance(r, dict):
            return r
        return {k: r.get(k) for k in ("fail", "skip", "drag_turn_deg", "xp", "open_mm", "pull_mm") if k in r}
    b = None
    for _ in range(1 + int(prm.get("redrag_n", 1))):
        d = yield from drag26b(env, pilot, extra, prm)
        if isinstance(d, dict) and d.get("fail"):
            if b is None:
                d["rounds"] = rounds
                return d
            rounds.append({"drag": brief(d)})
            break
        b = yield from bow26(env, pilot, extra, prm)
        rounds.append({"drag": brief(d), "bow": brief(b)})
        if not (isinstance(b, dict) and b.get("fail") in _REDRAG):
            break
    if isinstance(b, dict):
        b["rounds"] = rounds
    return b


def _speeds30(env):
    """The keychain parts' largest linear and angular speeds (m/s, rad/s)."""
    lin = ang = 0.0
    for p in parts(env).values():
        v = np1(p.entity.get_dofs_velocity()).reshape(-1)
        lin, ang = max(lin, float(np.linalg.norm(v[:3]))), max(ang, float(np.linalg.norm(v[3:6])))
    return lin, ang


def _poses30(env):
    """Every keychain part's position and rotation matrix."""
    return {t: (np1(p.entity.get_pos()).reshape(3).copy(), quat_to_mat(np1(p.entity.get_quat()).reshape(4)))
            for t, p in parts(env).items()}


def _moved30(a, b):
    """The largest translation (m) and turn (rad) of any part between the pose sets a and b."""
    d = r = 0.0
    for t in a:
        d = max(d, float(np.linalg.norm(a[t][0] - b[t][0])))
        r = max(r, math.acos(max(-1.0, min(1.0, (float(np.trace(a[t][1].T @ b[t][1])) - 1.0) / 2.0))))
    return d, r


def _rest30(env, pilot, p, q, g, prm):
    """Hold (p, q, g) until no part has moved more than rest_d nor turned more than rest_rot (deg) over the last
    rest_s (the parts' speeds chatter at up to 20 mm/s on the table), at most rest_max s.  Returns (seconds held,
    at rest)."""
    dt = env.control_dt
    win, n_max = max(1, int(prm.get("rest_s", 0.5) / dt)), int(prm.get("rest_max", 8.0) / dt)
    hist = [_poses30(env)]
    for k in range(n_max):
        yield pilot.action(p, q, g)
        hist = (hist + [_poses30(env)])[-(win + 1):]
        if len(hist) > win:
            d, r = _moved30(hist[0], hist[-1])
            if d < prm.get("rest_d", 0.001) and r < math.radians(prm.get("rest_rot", 2.0)):
                return round((k + 1) * dt, 2), True
    return round(n_max * dt, 2), False


def _key1_state30(env, prm):
    """Key 1 as it lies: face up (its z over face_up_z; with d_mirror face down as well, its z under -face_up_z: pitch26
    pitches it to the mirrored side), its origin in front_box (x0, x1, y0, y1), its lowest point over the table, its
    tip's heading."""
    kp, R = key1_pose(env)
    x0, x1, y0, y1 = prm.get("front_box", (0.24, 0.46, -0.42, -0.10))
    tip = R[:, 0] - UP * float(R[:, 0] @ UP)
    st = {"z_up": round(float(R[2, 2]), 3), "xy": np.round(kp[:2], 3).tolist(),
          "low_mm": round((float(verts(env.key)[:, 2].min()) - TABLE_Z) * 1e3, 1),
          "tip_deg": round(math.degrees(math.atan2(float(tip[1]), float(tip[0]))), 1),
          "face_up": bool(R[2, 2] > prm.get("face_up_z", 0.85)), "front": bool(x0 <= kp[0] <= x1 and y0 <= kp[1] <= y1)}
    flat = st["face_up"] or (bool(prm.get("d_mirror")) and bool(R[2, 2] < -prm.get("face_up_z", 0.85)))
    st["ok"] = flat and st["front"]
    return st


def _blade_free30(env, prm):
    """drag22b's test of key 1 as it lies (drag19's): a blade station (drag_stations) whose open fingers, at
    either of drag_opens, come down on nothing and trap nothing; else a bow station (BOW_STATIONS, drag22b's
    fallback).  Returns "blade", "bow" or None."""
    for name, st_x in (("blade", prm.get("drag_stations", (0.016, 0.013, 0.010, 0.007, 0.004))),
                       ("bow", BOW_STATIONS)):
        plans = plan_blade(env, stations=st_x, dz=prm.get("dz", 0.0005))
        for o in prm.get("drag_opens", (G.OPEN_CLEAR, G.OPEN_CLEAR + 0.003)):
            hits = bow_hits_open(env, plans, o)
            if any(round(x, 4) in hits and hits[round(x, 4)]["land"] == 0 and hits[round(x, 4)]["trap"] == 0
                   for x in st_x):
                return name
    return None


def _plan_fob30(env, phis=(0.0,), prm=None):
    """grasp_target_key_from_keychain's pinch plan (plan_pinch) for the fob lying on the table: its PINCH stations
    on the measured hulls, the fingers level across it; with phis (deg) the closing axis also turned about the
    vertical from plan_pinch's (a round fob pinched across another diameter, the fingers off a wall beside it).  The
    fingertips at the lowest of TABLE_Z + TIP_OVER + k relay_tip_step (k = 0, 1, ...) at which the fingers, swept
    from open to closed, touch none of the other parts' hulls (_blocked 0), while on either pad's side the fob's
    edge stands at least relay_pinch_min over the tips (of its points over the tips, the highest within EDGE_TOL
    of the outermost: where the closing pad bears; the fob's 4 mm plate is 2.6 mm wider a side than its boss).  A
    (station, turn) with no such height is blocked and never flown.  Returns (clear, blocked): clear as
    (fingertips' centre, closing axis, half width, k, station, turn, edge over the tips) for every clear (station,
    turn), the lowest tips first, then plan_pinch's own axis, then the longer edge on the pads; blocked as
    [station mm, turn, _blocked at the lowest tips, edge over them mm] for the others."""
    prm = prm or {}
    # the edge, not the fob's top: a top 4 mm over the tips would fly pinches whose pads bear on 0.1-1.4 mm of edge
    # (the tips over the fob's top and the edge: 10.4 and 0.8 mm on seed 9, 7.4 and 1.4 on seed 14, 9.4 and 0.4
    # on seed 1, 6.4 and 0.1 on seed 6); relay_pinch_min 2.5 mm, as plan_ring_grip's rg_contact_min
    step, stand_min = prm.get("relay_tip_step", 0.001), prm.get("relay_pinch_min", 0.0025)
    # the swept fingers kept relay_pick_margin (2.5 mm) off the other parts.  At G's MARGIN (1 mm) seed 3's pinch
    # (12.8 mm, 0 deg) put its right frame on key 1 at 6.1 N and seed 9's second its right frame on key 3 at 3.3 N;
    # on the relay-start states (stations every 2 mm, turns every 5 deg) 2.5 mm takes the clear pinches from 16, 17,
    # 18, 11 and 0 (seeds 3, 9, 14, 19 and 18) to 9, 5, 4, 3 and 0: seed 3's (12.8, 0) out, a pinch still flown on
    # the four
    margin = prm.get("relay_pick_margin", 0.0025)
    part = env.keychain["fob"]
    p = np1(part.entity.get_pos()).reshape(3)
    R = quat_to_mat(np1(part.entity.get_quat()).reshape(4))
    own = np.concatenate(G._hulls(part))
    others = [h for t, q in parts(env).items() if t != "fob" for h in G._hulls(q)]
    v0 = R[:, 0] - UP * R[2, 0]
    v0 = v0 / np.linalg.norm(v0) if np.linalg.norm(v0) > 0.3 else unit(np.cross(R[:, 1], UP))
    u0 = np.cross(UP, v0)
    stations = G.PINCH["key_fob"]
    if prm.get("relay_pick_stations") == "hull":
        # every relay_station_step along the fob's hull, 2 mm in from its ends, not PINCH's five
        e = (own - p) @ R[:, 0]
        stations = tuple(float(x) for x in np.arange(float(e.min()) + 0.002, float(e.max()) - 0.002 + 1e-9,
                                                     prm.get("relay_station_step", 0.002)))
    clear, blocked = [], []
    for phi in phis:
        a = math.radians(phi)
        u, v = math.cos(a) * u0 + math.sin(a) * v0, math.cos(a) * v0 - math.sin(a) * u0
        for xp in stations:
            c = p + R @ np.array([xp, 0.0, 0.0])
            lu, lv = (own - c) @ u, (own - c) @ v
            under = np.abs(lv) <= G.PAD_HALF_W
            if not under.any():
                continue
            hi, lo = lu[under].max(), lu[under].min()
            on_hi, on_lo = lu[under] >= hi - G.EDGE_TOL, lu[under] <= lo + G.EDGE_TOL
            grip = min(np.ptp(lv[under][on_hi]), np.ptp(lv[under][on_lo]))
            c = c + u * 0.5 * (hi + lo)
            half = 0.5 * (hi - lo)
            z_f, u_f = own[under] @ UP, lu[under] - 0.5 * (hi + lo)
            first, found = None, None
            for k in range(int(prm.get("relay_tip_steps", 16))):
                z_tip = TABLE_Z + G.TIP_OVER + k * step
                m = z_f >= z_tip
                if not m.any():
                    break
                zs, us = z_f[m], u_f[m]
                stand = min(float(zs[us >= us.max() - G.EDGE_TOL].max()),
                            float(zs[us <= us.min() + G.EDGE_TOL].max())) - z_tip
                if stand < stand_min:
                    first = first or (None, stand)
                    break
                n = _blocked30(others, c, u, v, UP, half, z_tip - c[2], margin)
                first = first or (n, stand)
                if n == 0:
                    found = (c + UP * (z_tip - c[2]), u, half, k, xp, phi, stand)
                    break
            if found is not None:
                clear.append(((found[3], phi != 0.0, -grip), found))
            else:
                blocked.append([round(xp * 1e3), round(phi), first[0] if first else None,
                                round(first[1] * 1e3, 1) if first else None])
    return [c for _, c in sorted(clear, key=lambda x: x[0])], blocked


def _blocked30(others, c, u, v, a, half, tip_w, margin):
    """grasp_target_key_from_keychain._blocked with its MARGIN as margin (m): how many of the other parts' hulls the
    two fingers touch, swept from open to closed (the closing axis u, the pads along v, the fingers up along a from
    their tips at c + a tip_w, 5 mm slices)."""
    n = 0
    for H in others:
        d = H - c
        loc = np.stack([d @ u, d @ v], axis=1)
        hh = d @ a - tip_w
        for z0 in np.arange(0.0, 0.035, 0.005):
            m = (hh >= z0 - 0.0005) & (hh <= z0 + 0.0055)
            if not m.any():
                continue
            reach = half + G.OPEN_CLEAR + G.FINGER_TIP_T + G.FINGER_SLOPE * (z0 + 0.005) + margin
            for box in ((half - margin, reach, -G.PAD_HALF_W - margin, G.PAD_HALF_W + margin),
                        (-reach, -half + margin, -G.PAD_HALF_W - margin, G.PAD_HALF_W + margin)):
                n += G._overlap(loc[m], box)
    return n


def _turn30(q0, q1):
    """The angle (rad) between the hand orientations q0 and q1."""
    return 2.0 * math.acos(min(1.0, abs(float(np.asarray(q0, float) @ np.asarray(q1, float)))))


def _pick_plan30(env, pilot, p_c, q_c, prm, skip=()):
    """The fob pick's legs from the hand at (p_c, q_c): rise to relay_z, over the fob, down onto it, for each clear
    _plan_fob30 candidate (relay_pick_phis) not in skip and both closing signs (the wrist's nearer first), the first
    whose open hand on the way down from the hover to 12 mm over the pinch keeps relay_part_clear off the other parts,
    whose legs all pass check_leg (the arm links 3 cm off the door, the hand relay_pick_hand_door) and whose grasp pose
    moved relay_pick_shift (OPEN_CLEAR) either way along the closing axis keeps the open hand relay_pick_hand_door off
    the door.  A blocked candidate is never flown.  Returns (pick or None, {"clear": clear candidates, "left": those not
    in skip, "blocked": the blocked ones, "tried": what was tried})."""
    dt = env.control_dt
    hd = prm.get("relay_pick_hand_door", 0.002)

    def n_of(dist, v, t_min=0.4):
        return max(2, int(max(t_min, dist / v) / dt))
    # the way down (seed 3: a re-pick's down, its open hand checked against nothing but the table and the door, put
    # the right frame on the ring at 15.5-29.9 N): the open hand's samples against the parts but the fob
    clear_dn, sample = prm.get("relay_part_clear", 0.005), prm.get("relay_sample", 0.002)
    H = _samples30([gm for link in env.robot.hand_ent.links for gm in link.geoms], sample)
    others = {t: _samples30(q.entity.geoms, sample) for t, q in parts(env).items() if t != "fob"}
    near = _near30(others, set(others))

    phis = prm.get("relay_pick_phis", (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 75.0, -75.0, 90.0))
    clear, blocked = _plan_fob30(env, tuple(phis), prm)
    cands = [(c[0], c[1], c[2], (round(c[4] * 1e3), round(c[5])), {"k": c[3], "edge_mm": round(c[6] * 1e3, 1)})
             for c in clear]
    cands = [c for c in cands if c[3] not in skip]
    info = {"clear": len(clear), "left": len(cands), "blocked": blocked, "tried": []}
    tried = info["tried"]
    z_c = TABLE_Z + prm.get("relay_z", 0.17)
    top = np.array([p_c[0], p_c[1], max(p_c[2], z_c)])
    c_now = quat_to_mat(q_c) @ pilot.closing_w
    rate, dq_max = math.radians(prm.get("relay_turn_rate", 25.0)), prm.get("relay_dq_max", 0.04)
    for tip, u0, half, key, about in cands:
        g_open = 2.0 * (half + G.OPEN_CLEAR)
        if g_open > pilot.max_gap - 0.0005:
            tried.append([*key, "too wide"])
            continue
        gp = tip + UP * pilot.tip_reach
        hover = np.array([gp[0], gp[1], max(gp[2] + 0.06, top[2])])
        low = gp + UP * 0.012
        L_o = closed_pts(env, pilot, g_open)
        L_h = _open30(pilot, H, g_open)
        n_dn = n_of(float(hover[2] - low[2]), 0.06)
        for u in sorted((u0, -u0), key=lambda w: -float(c_now @ w)):
            q_p = pilot.quat_for(-UP, u)
            n_ov = max(n_of(float(np.linalg.norm(hover - top)), 0.08, 1.5), int(_turn30(q_c, q_p) / rate / dt))
            legs = [("rise", segment(p_c, q_c, top, q_c, n_of(float(top[2] - p_c[2]), 0.05))),
                    ("over", segment(top, q_c, hover, q_p, n_ov)),
                    ("down", segment(hover, q_p, low, q_p, n_dn)
                     + segment(low, q_p, gp, q_p, max(2, int(1.2 / dt))))]
            q_f, why, hd_mm = None, None, None
            Wh, d_dn = L_h @ quat_to_mat(q_p).T, math.inf
            for pp, _ in legs[2][1][:n_dn]:
                d, w = _clear30(np.asarray(pp, float) + Wh, near, clear_dn)
                if d < clear_dn:
                    d_dn, why = d, "down: " + w
                    break
            for name, leg in legs if why is None else ():
                ok, rr, q_f = check_leg(env, pilot, leg, L_o, hand_table=0.0 if name == "down" else 0.01,
                                        hand_door=hd, q_from=q_f, dq_max=dq_max)
                if name == "down":
                    hd_mm = rr.get("hand_door")
                if not ok:
                    why = name + ": " + ",".join(rr.get("why", []))
                    break
            shift, hs_mm = prm.get("relay_pick_shift", G.OPEN_CLEAR), None
            if why is None and shift > 0:
                # the arm yields along all three axes in the close (close_on_key; seed 10: planned 3.4 mm off the door,
                # stopped by the ik guard at 0.6 mm): the grasp pose moved shift either way along the closing axis
                # keeps the open hand relay_pick_hand_door off the door (seed 10: 0.9 mm, its one pick left out)
                boxes = door_all_boxes(env)
                Wo = L_o @ quat_to_mat(q_p).T
                d_s = min(box_clear(gp + s_ * u + Wo, boxes) for s_ in (shift, -shift))
                hs_mm = round(d_s * 1e3, 1)
                if d_s < hd:
                    why = "shift: hand_door"
            tried.append([*key, round(float(c_now @ u), 2), hd_mm, why or "ok"] + ([hs_mm] if shift > 0 else [])
                         + [_mm30(d_dn)])
            if why is None:
                about = dict(about, tip_mm=round(float(tip[2] - TABLE_Z) * 1e3, 1))
                return (gp, u, q_p, g_open, hover, low, L_o, legs, q_f, key, top, z_c, about), info
    return None, info


def _hanging_low30(env, names=None):
    """The lowest point over the table of the parts named (default: all but the fob) (m)."""
    return min(float(verts(p)[:, 2].min()) for t, p in parts(env).items()
               if (t in names if names is not None else t != "fob")) - TABLE_Z


def _samples30(geoms, step):
    """geoms' collision hulls, their faces sampled about step apart (surface_points), kept one point per cube
    of step / 2 (surface_points grids a face by its longest edge, so a long thin face gets its points packed across
    it: at 2 mm the hand had 373k points and keys 1-3 and the ring 87k in seed 7's relay), grouped by link, each
    group in its link's frame: [(link, (n, 3))]."""
    by = {}
    for g in geoms:
        by.setdefault(g.link.idx, (g.link, []))[1].append(surface_points(np1(g.get_verts()).reshape(-1, 3), step))
    out = []
    for link, Ws in by.values():
        p, R = np1(link.get_pos()).reshape(3), quat_to_mat(np1(link.get_quat()).reshape(4))
        L = (np.concatenate(Ws) - p) @ R
        _, keep = np.unique(np.floor(L / (0.5 * step)).astype(np.int64), axis=0, return_index=True)
        out.append((link, L[np.sort(keep)]))
    return out


def _world30(samples):
    """_samples30's points where their links are now (world, (n, 3))."""
    return np.concatenate([np1(link.get_pos()).reshape(3) + L @ quat_to_mat(np1(link.get_quat()).reshape(4)).T
                           for link, L in samples])


def _open30(pilot, samples, gap):
    """The hand's _samples30 in the grasp frame with the fingers at gap (closed_pts' way: each finger link
    moved along the closing axis by half the gap's change, the side from the link's place)."""
    gp, Rw = pilot.grasp_now(), quat_to_mat(pilot._wrist()[1])
    g_now, c_loc = pilot.gap_now(), pilot.closing_w
    out = []
    for link, L in samples:
        P = (np1(link.get_pos()).reshape(3) + L @ quat_to_mat(np1(link.get_quat()).reshape(4)).T - gp) @ Rw
        s = float(np.mean(P @ c_loc))
        if ("left" in link.name or "right" in link.name) and abs(s) > 0.002:
            P = P + np.sign(s) * c_loc * 0.5 * (gap - g_now)
        out.append(P)
    return np.concatenate(out)


def _resting30(env, held="fob", hang=()):
    """The keychain parts borne from below now, by contact presence (a contact counts whatever its force: a key
    lying on the table can bear 1 mN on one contact): touching the table, the door or another fixed body, or
    touching a part so borne.  held (in the hand) and hang (the chain carried with it, which hangs from it and moves
    with the hand; relay30's hanging parts from the lift until the chain is let go) aside: so the ring's contacts
    with the parts it threads bear only where the ring itself lies."""
    names = _gnames(env)
    c = env.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
    ga, gb = np1(c["geom_a"]).ravel().astype(int), np1(c["geom_b"]).ravel().astype(int)
    loose = set(parts(env)) - {held} - set(hang)
    on, pairs = set(), set()
    for i in range(len(ga)):
        a, b = names.get(int(ga[i]), "?"), names.get(int(gb[i]), "?")
        for x, y in ((a, b), (b, a)):
            if x in loose and (y in ("table", "?") or y.startswith("door:")):
                on.add(x)
        if a in loose and b in loose:
            pairs.add((a, b))
    grown = True
    while grown:
        grown = False
        for a, b in pairs:
            for x, y in ((a, b), (b, a)):
                if y in on and x not in on:
                    on.add(x)
                    grown = True
    return on


def _near30(P, on):
    """The parts named in on where they are now (P: their _samples30), for _clear30: (a KD-tree over their points,
    each point's part, the names, the points' box), or None where on is empty."""
    names = sorted(on)
    if not names:
        return None
    Ws = [_world30(P[t]) for t in names]
    X = np.concatenate(Ws)
    return cKDTree(X), np.concatenate([np.full(len(W), k) for k, W in enumerate(Ws)]), names, X.min(0), X.max(0)


def _clear30(W, near, cap):
    """The least distance (m) from the points W to the parts of near (_near30) and that part's name, looked for
    only up to cap: (inf, None) where nothing is nearer.  Only W's points in the parts' box grown by cap are looked
    up, in one tree built over the parts (built per call over the hand's points, it took 9.4 s a pose on seed 7)."""
    if near is None:
        return math.inf, None
    tree, who, names, lo, hi = near
    W = W[np.all((W >= lo - cap) & (W <= hi + cap), axis=1)]
    if not len(W):
        return math.inf, None
    d, j = tree.query(W, k=1, distance_upper_bound=cap)
    k = int(np.argmin(d))
    return (float(d[k]), names[int(who[j[k]])]) if np.isfinite(d[k]) else (math.inf, None)


def _mm30(d):
    """A distance (m) in mm for the record: None where it is inf (nothing within the search)."""
    return None if d == math.inf else round(d * 1e3, 1)


def _touch30(env, held="fob"):
    """The hand's contact force (N) on each keychain part but held, now: {part: N}."""
    names, out = set(parts(env)) - {held}, {}
    for pair, f, _ in contacts15(env, top=64, who=("hand:",)):
        a, b = pair.split(" / ")
        x = b if a.startswith("hand:") else a
        if x in names:
            out[x] = out.get(x, 0.0) + f
    return out


def _guarded30(env, pilot, poses, gap, f_max, touch_f, rec):
    """guarded over poses (grasp poses, the fingers at gap): stopped where the hand or a finger bears more than
    f_max or the hand's contact on a keychain part but the fob passes touch_f (_touch30); rec gets the peaks.
    Returns (reached, the last pose sent, None or the stop)."""
    p = None
    for i, (pp, qq) in enumerate(poses):
        yield pilot.action(pp, qq, gap)
        p = np.asarray(pp, float)
        f, f_fing = hf(pilot), max(G._finger_forces(pilot))
        t, ft = max(_touch30(env).items(), key=lambda kv: kv[1], default=(None, 0.0))
        rec["f_max"] = round(max(rec.get("f_max", 0.0), f, f_fing), 2)
        if ft > rec.get("touch_max", [None, 0.0])[1]:
            rec["touch_max"] = [t, round(ft, 2)]
        if ft > touch_f:
            return False, p, {"step": i + 1, "of": len(poses), "part": t, "touch_N": round(ft, 2)}
        if f > f_max or f_fing > f_max:
            return False, p, {"step": i + 1, "of": len(poses), "part": None, "hand_N": round(f, 2),
                              "finger_N": round(f_fing, 2)}
    return True, p, None


def _run_clear30(env, pilot, poses, g, Lg, H, P, prm, held="fob", f_guard=None, rec=None, touch_f=None, hang=(),
                 f_stop=None):
    """poses sent (gap g) while the hand keeps relay_part_clear off every keychain part borne from below
    (_resting30, held and the chain carried with it, hang, aside): before each step the hand where it is (H: its
    links' samples, measured) and where the step puts it (Lg: its samples in the grasp frame, the command with the
    admittance offset), against those parts where they are (P).  The hand never lowered nearer.  With touch_f (N)
    the parts may be touched instead: stopped where the hand's contact on any part but held exceeds touch_f (its
    peak in rec["touch_max"]).  With f_guard, stopped as well where the hand's force rises f_guard over its start
    (its peak in rec["f_max"]); with f_stop (N), after the first step whose hand force (fread: the end-of-step
    reading or the step's largest 10 ms mean) passes f_stop, as lower63 lowers a held part (put_f).  Returns
    (the steps sent, None or the stop)."""
    clear = prm.get("relay_part_clear", 0.005)
    f0 = float(np.linalg.norm(pilot.hand_force()))
    for i, (pp, qq) in enumerate(poses):
        f = float(np.linalg.norm(pilot.hand_force()))
        if rec is not None:
            rec["f_max"] = round(max(rec.get("f_max", 0.0), f), 2)
        if f_guard is not None and f > f0 + f_guard:
            return i, {"step": i, "of": len(poses), "part": None, "hand_N": round(f, 2), "start_N": round(f0, 2)}
        if touch_f is not None:
            t, ft = max(_touch30(env, held).items(), key=lambda kv: kv[1], default=(None, 0.0))
            if rec is not None and ft > rec.get("touch_max", [None, 0.0])[1]:
                rec["touch_max"] = [t, round(ft, 2)]
            if ft > touch_f:
                return i, {"step": i, "of": len(poses), "part": t, "touch_N": round(ft, 2)}
        else:
            on = _resting30(env, held, hang)
            if on:
                near = _near30(P, on)
                d_h, w_h = _clear30(_world30(H), near, clear)
                d_c, w_c = _clear30(np.asarray(pp, float) + pilot.bias + Lg @ quat_to_mat(qq).T, near, clear)
                if min(d_h, d_c) < clear:
                    return i, {"step": i, "of": len(poses), "part": w_h if d_h <= d_c else w_c,
                               "hand_mm": _mm30(d_h), "command_mm": _mm30(d_c), "resting": sorted(on)}
        yield pilot.action(pp, qq, g)
        if f_stop is not None:
            f_p = fread(pilot)
            if f_p > f_stop:
                return i + 1, {"step": i + 1, "of": len(poses), "part": None, "put_N": round(f_p, 2)}
    return len(poses), None


def _site_clear30(legs_of, Lg, P, on, prm):
    """The first of the sites relay_site + relay_site_offs whose predicted down and lay legs (legs_of(site): the
    grasp poses) keep the hand (Lg, grasp frame, turned about the vertical by each of the relay_carry_yaws: the
    carry and the yaw to relay_tip_dir turn it) relay_part_clear off the parts borne from below now (on, P), or
    None; with each site's clearance (mm: the first under relay_part_clear found, where the site fails; None where
    it passes)."""
    clear = prm.get("relay_part_clear", 0.005)
    site0 = np.asarray(prm.get("relay_site", (0.34, -0.30)), float)
    near, seen = _near30(P, on), []
    for off in prm.get("relay_site_offs", ((0.0, 0.0), (0.03, 0.0), (-0.03, 0.0), (0.0, 0.03), (0.0, -0.03))):
        site = site0 + np.asarray(off, float)
        worst, legs = math.inf, legs_of(site)[::2]
        for yaw in prm.get("relay_carry_yaws", (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)):
            Rz = axis_angle(UP, math.radians(yaw))
            for pp, qq in legs:
                worst = min(worst, _clear30(np.asarray(pp, float) + Lg @ (Rz @ quat_to_mat(qq)).T, near, clear)[0])
                if worst < clear:
                    break
            if worst < clear:
                break
        seen.append([np.round(site, 3).tolist(), _mm30(worst)])
        if worst >= clear:
            return site, seen
    return None, seen


def _pull30(env, pilot, p_e, q_p, g_h, L_o, q_f, H, P, prm, hang=()):
    """relay_pull (m): the fob still held at the lay's end and key 1 lying face up in front_box but not free
    (_blade_free30 None): the hand drawn relay_pull along key 1's bow heading (its -x made level) at its height,
    never lowered, the ring dragging key 1 bow first; the hand kept relay_part_clear off the parts borne from below
    (_run_clear30) and stopped where its force rises relay_pull_f over its start (drag's f_guard).  Returns (the
    last pose sent, q_f (None where the pull was cut short: the next leg is checked from the measured joints), the
    record or None where key 1 is not so)."""
    st = _key1_state30(env, prm)
    if not (st["face_up"] and st["front"]):
        return p_e, q_f, None
    rec = {"k1_before": st, "free_before": _blade_free30(env, prm)}
    if rec["free_before"] is not None:
        return p_e, q_f, rec
    _, Rk = key1_pose(env)
    xl = Rk[:, 0] - UP * float(Rk[:, 0] @ UP)
    if float(np.linalg.norm(xl)) < 0.3:
        rec["why"] = "no bow heading"
        return p_e, q_f, rec
    h = -unit(xl)
    rec["dir"] = np.round(h, 3).tolist()
    p_e = np.asarray(p_e, float)
    p_s, q_n, n = yield from _drive30(env, pilot, p_e, q_p, p_e + h * prm.get("relay_pull", 0.05), g_h, L_o, q_f, H,
                                      P, prm, prm.get("relay_v_pull", 0.02), prm.get("relay_pull_f", 3.0), rec,
                                      hang=hang)
    if n is None:
        return p_e, q_f, rec
    rec.update({"k1_after": _key1_state30(env, prm), "free_after": _blade_free30(env, prm)})
    return p_s, q_n, rec


def _drive30(env, pilot, p0, q, p1, g, L, q_f, H, P, prm, v, f_guard, rec, held="fob", what="pull", hand_table=0.003,
             touch_f=None, hang=()):
    """The relay's one way of moving the keychain with the hand: straight from p0 to p1 (wrist q, gap g) at v (m/s), the
    leg through check_leg first (the hand L relay_hand_door off the door, hand_table over the table, from q_f), then
    sent by _run_clear30 (relay_part_clear off the parts borne from below, held aside, or with touch_f the parts touched
    at most touch_f; stopped where the hand's force rises f_guard over its start).  Returns (the last pose sent, q_f
    after (None where cut short), the steps sent or None where the check failed); rec gets "why", or the stop and the
    distance sent."""
    dt = env.control_dt
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    leg = segment(p0, q, p1, q, max(2, int(max(0.4, float(np.linalg.norm(p1 - p0)) / v) / dt)))
    ok, rr, q_l = check_leg(env, pilot, leg, L, hand_table=hand_table,
                            hand_door=prm.get("relay_hand_door", 0.005), q_from=q_f)
    if not ok:
        rec["why"] = what + ": " + ",".join(rr.get("why", []))
        return p0, q_f, None
    Lg = None if touch_f is not None else (_world30(H) - pilot.grasp_now()) @ quat_to_mat(pilot._wrist()[1])
    n, stop = yield from _run_clear30(env, pilot, leg, g, Lg, H, P, prm, held=held, f_guard=f_guard, rec=rec,
                                      touch_f=touch_f, hang=hang)
    p_s = leg[n - 1][0] if n else p0
    rec.update({"stop": stop, "sent_mm": round(float(np.linalg.norm(p_s - p0)) * 1e3, 1)})
    return p_s, (q_l if n == len(leg) else None), n


def _props30(env):
    """Where the fob bears on the other keychain parts now (its contacts with them over 2 mN): (n, 3) points."""
    names = _gnames(env)
    c = env.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True)
    ga, gb = np1(c["geom_a"]).ravel().astype(int), np1(c["geom_b"]).ravel().astype(int)
    f = np.linalg.norm(np1(c["force"]).reshape(-1, 3), axis=1)
    pos = np1(c["position"]).reshape(-1, 3)
    others = set(parts(env)) - {"fob"}
    out = []
    for i in range(len(ga)):
        a, b = names.get(int(ga[i]), "?"), names.get(int(gb[i]), "?")
        if f[i] > 0.002 and "fob" in (a, b) and (b if a == "fob" else a) in others:
            out.append(pos[i])
    return np.asarray(out, float).reshape(-1, 3)


def _push_plan30(env, pilot, p_c, q_c, L_c, prm):
    """_push30's push from the hand at (p_c, q_c), closed (L_c: its points in the grasp frame): for each direction h
    (level, from the centre of the fob's props (_props30) towards its centre, turned relay_push_thetas about the
    vertical: none towards the props), the hand turned so its closing axis lies along h (a finger's outer face
    pushes), its tips 1 mm under the lowest point of the fob's rim at the rear along h (at least relay_push_tip_z
    over the table), relay_push_back short of the rim; the legs up (to relay_z), over, down, the push (relay_push_len
    past the rim) and up 60 mm.  Returns the first push whose down keeps the hand 2 mm off the fob and whose legs
    pass check_leg ((h, q_h, legs, push start, push end) or None), a row per direction, the props."""
    dt = env.control_dt
    Wf = verts(env.keychain["fob"])
    props = _props30(env)
    h0 = Wf.mean(0) - props.mean(0) if len(props) else np.zeros(3)
    h0 = h0 - UP * float(h0 @ UP)
    h0 = unit(h0) if float(np.linalg.norm(h0)) > 1e-4 else np.array([1.0, 0.0, 0.0])
    tree_f = cKDTree(Wf)
    z_c = TABLE_Z + prm.get("relay_z", 0.17)
    c_now = quat_to_mat(q_c) @ pilot.closing_w
    tip_z, back = prm.get("relay_push_tip_z", 0.0015), prm.get("relay_push_back", 0.006)
    p_len, p_v = prm.get("relay_push_len", 0.02), prm.get("relay_push_v", 0.01)

    def n_of(dist, v):
        return max(2, int(max(0.4, dist / v) / dt))

    rows = []
    for th in prm.get("relay_push_thetas", (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0)):
        h = axis_angle(UP, math.radians(th)) @ h0
        q_h = pilot.quat_for(-UP, h if float(c_now @ h) >= 0 else -h)
        Lw = L_c @ quat_to_mat(q_h).T
        f_down = float(-(Lw @ UP).min())
        s_ = Wf @ h
        rear = float(s_.min())
        band = Wf[s_ <= rear + 0.002]
        z_t = max(TABLE_Z + tip_z, float(band[:, 2].min()) - 0.001)
        # the push led by the hand's points that meet the fob (under its top with the tips at z_t), not the whole
        # hand's: its body reaches further along h but passes over the fob (seeds 9 and 19 pushed nothing so)
        low = (Lw @ UP) <= -f_down + (float(Wf[:, 2].max()) - z_t)
        f_plus = float((Lw[low] @ h).max())
        bm = band.mean(0)
        g_s = bm + h * (rear - float(bm @ h) - back - f_plus)
        g_s[2] = z_t + f_down
        g_e = g_s + h * (back + p_len)
        over = np.array([g_s[0], g_s[1], z_c])
        p_up = np.array([p_c[0], p_c[1], z_c])
        n_up = max(n_of(float(np.linalg.norm(p_up - p_c)), 0.04),
                   int(_turn30(q_c, q_h) / math.radians(prm.get("relay_turn_rate", 25.0)) / dt))
        legs = {"up": segment(p_c, q_c, p_up, q_h, n_up),
                "over": segment(p_up, q_h, over, q_h, n_of(float(np.linalg.norm(over - p_up)), 0.05)),
                "down": segment(over, q_h, g_s, q_h, n_of(float(over[2] - g_s[2]), 0.03)),
                "push": segment(g_s, q_h, g_e, q_h, n_of(float(np.linalg.norm(g_e - g_s)), p_v)),
                "rise": segment(g_e, q_h, g_e + UP * 0.06, q_h, n_of(0.06, 0.03))}
        d_fob = min(float(tree_f.query(np.asarray(pp, float) + Lw, k=1, distance_upper_bound=0.002)[0].min())
                    for pp, _ in legs["down"])
        row = {"theta": th, "tip_mm": round((z_t - TABLE_Z) * 1e3, 1), "lead_mm": round(f_plus * 1e3, 1)}
        why, q_f = ("down: fob under 2 mm" if d_fob < 0.002 else None), None
        for name, leg in legs.items():
            if why is not None:
                break
            ok, rr, q_f = check_leg(env, pilot, leg, L_c, hand_table=0.0005 if name in ("down", "push", "rise")
                                    else 0.003, hand_door=prm.get("relay_hand_door", 0.005), q_from=q_f)
            if not ok:
                why = name + ": " + ",".join(rr.get("why", []))
        row["why"] = why or "ok"
        rows.append(row)
        if why is None:
            return (h, q_h, legs, g_s, g_e), rows, props
    return None, rows, props


def _push30(env, pilot, p_c, q_c, g0, prm):
    """relay30's fallback where no pinch of the fob is clear: the fob pushed off the parts it lies on, the other parts
    touched, not pressed.  The fingers closed (relay_push_gap) where the hand is, _push_plan30's push flown: up, over,
    down (at 0.01 m/s from 12 mm off the nearest part, its last 12 mm at the latest; stopped at a force rise of
    relay_f_guard), the push at relay_push_v (stopped at a rise of relay_push_f), both stopped where the hand's contact
    on a part but the fob passes relay_push_touch_f (_run_clear30's touch_f); up 60 mm (checked from the measured
    joints), the fingers opened to g0 again, at rest.  Returns (the hand's (p, q, g) after, or None where its rise fails
    the check; the record: the rows, "fail" ("no push clears": nothing flown), the down's and the push's stops, the
    touch peak)."""
    dt = env.control_dt
    g_cl, touch_f = prm.get("relay_push_gap", 0.0005), prm.get("relay_push_touch_f", 1.0)
    rec = {"down": {}, "push": {}}
    n_cl = max(2, int(0.4 / dt))
    for k in range(n_cl):
        yield pilot.action(p_c, q_c, g0 + (g_cl - g0) * (k + 1) / n_cl)
    for _ in range(4):
        yield pilot.action(p_c, q_c, g_cl)
    L_c = local_pts(env, pilot)
    plan, rec["rows"], props = _push_plan30(env, pilot, p_c, q_c, L_c, prm)
    rec["props"] = len(props)
    p_r, q_r = np.asarray(p_c, float), np.asarray(q_c, float)
    if plan is None:
        rec["fail"] = "no push clears"
    else:
        _, q_h, legs, g_s, g_e = plan
        for name in ("up", "over"):
            for pp, qq in legs[name]:
                yield pilot.action(pp, qq, g_cl)
        # the down at 0.03 m/s while the closed hand is 12 mm or more off every keychain part (the fob too), the rest
        # at 0.01 m/s, all of it stopped where the hand's contact on a part but the fob passes touch_f or its force
        # rises relay_f_guard (seed 4: the down's upper part, unguarded, met key 1 at 2.54 N)
        down, sample = legs["down"], prm.get("relay_sample", 0.002)
        near = _near30({t: _samples30(q.entity.geoms, sample) for t, q in parts(env).items()}, set(parts(env)))
        Lw = ((_world30(_samples30([gm for link in env.robot.hand_ent.links for gm in link.geoms], sample))
               - pilot.grasp_now()) @ quat_to_mat(pilot._wrist()[1])) @ quat_to_mat(q_h).T
        n_fast = next((i for i, (pp, _) in enumerate(down) if _clear30(np.asarray(pp, float) + Lw, near, 0.012)[0]
                       < 0.012), len(down))
        n_fast = min(n_fast, max(0, len(down) - int(0.012 / 0.03 / dt)))
        n_f, stop = yield from _run_clear30(env, pilot, down[:n_fast], g_cl, None, None, None, prm,
                                            f_guard=prm.get("relay_f_guard", 2.0), rec=rec["down"], touch_f=touch_f)
        p_d0 = down[n_f - 1][0] if n_f else legs["over"][-1][0]
        rec["down"]["fast_mm"] = round(float(legs["over"][-1][0][2] - p_d0[2]) * 1e3, 1)
        if stop is not None:
            rec["down"]["stop"], p_s, n_d = stop, p_d0, None
        else:
            p_s, _, n_d = yield from _drive30(env, pilot, p_d0, q_h, g_s, g_cl, L_c, None, None, None, prm, 0.01,
                                              prm.get("relay_f_guard", 2.0), rec["down"], what="down",
                                              hand_table=0.0005, touch_f=touch_f)
        if n_d is not None and rec["down"].get("stop") is None:
            p_s, _, _ = yield from _drive30(env, pilot, g_s, q_h, g_e, g_cl, L_c, None, None, None, prm,
                                            prm.get("relay_push_v", 0.01), prm.get("relay_push_f", 3.0), rec["push"],
                                            what="push", hand_table=0.0005, touch_f=touch_f)
        p_r, q_r = np.asarray(p_s, float) + UP * 0.06, q_h
        rise = segment(p_s, q_h, p_r, q_h, max(2, int(2.0 / dt)))
        ok, rr, _ = check_leg(env, pilot, rise, L_c, hand_table=0.0,
                              hand_door=prm.get("relay_hand_door", 0.005))
        if not ok:
            rec["fail"] = "rise: " + ",".join(rr.get("why", []))
            return None, rec
        for pp, qq in rise:
            yield pilot.action(pp, qq, g_cl)
    for k in range(n_cl):
        yield pilot.action(p_r, q_r, g_cl + (g0 - g_cl) * (k + 1) / n_cl)
    rec["rest_s"], rec["at_rest"] = yield from _rest30(env, pilot, p_r, q_r, g0, prm)
    return (p_r, q_r, g0), rec


def relay30(env, pilot, extra, prm):
    """Key 1 at rest face up in front_box: done.  Else, at most relay_max times: the keychain picked up by its fob
    (plan_pinch's plan for it, the fingertips as low as the fingers clear the other parts, _plan_fob30; with no clear
    pinch the fob pushed off what it lies on once a relay (_push30) and the pinch planned again, key 1's face or free
    test changed by the push or still no clear pinch failing the stage; the closing sign nearer the wrist's, touch_off
    and close_on_key), lifted to relay_z, carried slowly over a site (relay_site, or the first of relay_site_offs off it
    whose down and lay keep the hand relay_part_clear off the parts lying on the table) and held while it stops
    swinging, let down until its lowest part is relay_drop over the table (relay_mode "drag": until key 1 is relay_touch
    over it, then moved relay_drag along key 1's -z made level while lowered relay_lower, so that key 1 tips onto its
    back), let go, the hand raised; at rest again.  Down and the lay stop where the hand would come within
    relay_part_clear of a part borne from below (_run_clear30) or after a step whose hand force passes put_f (3 N, the
    held part's put-down stop), and the chain is let go there (the record's "drop").  A re-lay starts only from rest.
    Every leg goes through the controller's IK check (check_leg: the arm links 3 cm off the door, the hand
    relay_hand_door), the carried keychain relay_chain_table over the table, no joint faster than relay_dq_max a step
    and no turn of the hand faster than relay_turn_rate (the controller loses a faster path); the way down onto the fob
    planned relay_part_clear off the other parts and all of it guarded, by force (relay_f_guard) and by touch on another
    part (relay_pick_touch_f)."""
    rec = {"tries": [], "relays": []}
    dt = env.control_dt
    hd = prm.get("relay_hand_door", 0.005)
    p_c, q_c = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float)
    g_c = float(pilot.gap_now())
    # key 1 still in the hand (a lay that found no path): the fingers bear on it.  Key 1 off the table with no
    # finger force read yet (the contact forces are read with a step): two hold steps read them
    k1_off = float(verts(env.key)[:, 2].min()) - TABLE_Z
    f_now = G._finger_forces(pilot)
    held_steps = 0
    if max(f_now) <= 0.5 and k1_off > prm.get("relay_hang_min", 0.01):
        for _ in range(2):
            yield pilot.action(p_c, q_c, g_c)
        held_steps = 2
        f_now = G._finger_forces(pilot)
    rec["release"] = {"forces": [round(f, 2) for f in f_now], "k1_off_mm": round(k1_off * 1e3, 1),
                      "held_steps": held_steps}
    if max(f_now) > 0.5:
        pilot._c03_release = True
        g_c = min(pilot.max_gap, g_c + 0.01)
        for pp, qq in segment(p_c, q_c, p_c, q_c, max(2, int(0.4 / dt))):
            yield pilot.action(pp, qq, g_c)
        for pp, qq in segment(p_c, q_c, p_c + UP * 0.03, q_c, max(2, int(0.6 / dt))):
            yield pilot.action(pp, qq, g_c)
        p_c = p_c + UP * 0.03

    def run(poses, g):
        for pp, qq in poses:
            yield pilot.action(pp, qq, g)

    def n_of(dist, v, t_min=0.4):
        return max(2, int(max(t_min, dist / v) / dt))

    n_max = int(prm.get("relay_max", 4))
    for i in range(n_max + 1):
        t_rest, at_rest = yield from _rest30(env, pilot, p_c, q_c, g_c, prm)
        st = _key1_state30(env, prm)
        st.update({"rest_s": t_rest, "at_rest": at_rest, "t": round(float(np1(env._ep_steps)[0]) * env.SIM_DT, 2)})
        if st["ok"] and prm.get("relay_need_free", True):
            # face up in front is not enough: drag22b must find key 1's blade (or bow) free of the other parts
            st["free"] = _blade_free30(env, prm)
            st["ok"] = st["free"] is not None
        rec["tries"].append(st)
        if st["ok"]:
            rec["n_relays"] = i
            return rec
        if i == n_max:
            break
        if not at_rest:
            rec["fail"] = "not at rest"
            return rec
        r = {}
        rec["relays"].append(r)
        # the fob pinched and held, up to relay_pick_tries pinches: one that lands more than relay_guard_tol high (on
        # another part), loads a pad under 0.5 N or lets the fob slip in the first relay_test_lift up is let go, the
        # hand back up its way down, and the next pinch planned from there
        skip, held, r["picks"] = set(), False, []
        hd_p = prm.get("relay_pick_hand_door", 0.002)
        pulled, pushed = not prm.get("relay_clear_pull", True), not prm.get("relay_push", True)
        for _ in range(int(prm.get("relay_pick_tries", 3)) + 1):
            pick, info = _pick_plan30(env, pilot, p_c, q_c, prm, skip)
            a = {"clear": info["clear"], "blocked": info["blocked"], "tried": info["tried"]}
            r["picks"].append(a)
            if pick is None and not pulled and (info["left"] or prm.get("relay_pull_blocked", False)):
                # no clear pinch of the fob clears the door (it lies against the frame), or (relay_pull_blocked) none
                # is clear: key 1 pulled out first along its tip by drag22b's free pull, the chain trailing it, and the
                # pinch planned again
                pulled = True
                res_p = yield from drag22b(env, pilot, extra, prm)
                a["clear_pull"] = res_p if not isinstance(res_p, dict) else {k: v for k, v in res_p.items()
                                                                             if k not in ("tries",)}
                if isinstance(res_p, dict) and res_p.get("fail"):
                    if not info["left"]:
                        rec["fail"] = "no clear pick (fob blocked)"
                        return rec
                    break
                p_c, q_c, g_c = np.asarray(pilot.last_p, float), np.asarray(pilot.last_q, float), float(pilot.gap_now())
                t_rest, _ = yield from _rest30(env, pilot, p_c, q_c, g_c, prm)
                st_a = _key1_state30(env, prm)
                if st_a["ok"] and prm.get("relay_need_free", True):
                    st_a["free"] = _blade_free30(env, prm)
                    st_a["ok"] = st_a["free"] is not None
                a.update({"rest_s": t_rest, "after_pull": st_a})
                if st_a["ok"]:
                    rec["tries"].append(st_a)
                    rec["n_relays"] = i
                    return rec
                continue
            if pick is None and info["clear"] == 0 and not pushed:
                # every pinch has the fingers on another part at every height it allows: the fob pushed off what it
                # lies on (_push30, once a relay, the other parts touched at most relay_push_touch_f), key 1's face
                # and free test the same after, and the pinch planned again (seed 18: the chain moved 14-27 mm,
                # the fob's tilt 15.3 -> 5.4 deg, key 1 still face down and free, 8 clear pinches after; wrist
                # 0.61 N, arm 0)
                pushed = True
                k1_b = [_key1_state30(env, prm)["face_up"], _blade_free30(env, prm)]
                end, a["push"] = yield from _push30(env, pilot, p_c, q_c, g_c, prm)
                if end is None:
                    rec["fail"] = "fob push rise leg"
                    return rec
                p_c, q_c, g_c = end
                a["push"]["k1"] = [k1_b, [_key1_state30(env, prm)["face_up"], _blade_free30(env, prm)]]
                if a["push"]["k1"][1] != k1_b:
                    rec["fail"] = "no clear pick (key 1 changed by the push)"
                    return rec
                if a["push"].get("fail") is None:
                    skip = set()
                    continue
            if pick is None and info["clear"] == 0:
                # no pinch clear, the push flown or none clear: none is flown
                rec["fail"] = "no clear pick (fob blocked)"
                return rec
            if pick is None:
                break
            gp, u, q_p, g_open, hover, low, L_o, legs, q_f, key, top, z_c, about = pick
            skip.add(key)
            a.update({"fob_station_mm": key[0], "turn_deg": key[1], **about, "g_open_mm": round(g_open * 1e3, 1)})
            yield from run(legs[0][1], g_c)
            yield from run(legs[1][1], g_open)
            # the whole way down guarded (seed 3: the down to 12 mm over the pinch, unguarded, met the ring and then
            # pressed the chain into the table, wrist 41.3 N): by force as the last 12 mm were (relay_f_guard) and by
            # touch on a part but the fob (relay_pick_touch_f), as the push's; any touch fails the pinch
            n_dn = n_of(float(hover[2] - low[2]), 0.06)
            n_sl = max(1, int(math.ceil(float(np.linalg.norm(gp - low)) / prm.get("relay_v_slow", 0.01) / dt)))
            a["down"] = {}
            reached, at, g_stop = yield from _guarded30(
                env, pilot, legs[2][1][:n_dn] + [(low + (gp - low) * (k + 1) / n_sl, q_p) for k in range(n_sl)],
                g_open, prm.get("relay_f_guard", 2.0), prm.get("relay_pick_touch_f", 1.0), a["down"])
            why = None
            if not reached:
                a["guard_stop_mm"] = round(float(at[2] - gp[2]) * 1e3, 1)
                a["down"]["stop"] = g_stop
                if g_stop["part"] is not None:
                    why = "touched " + g_stop["part"]
                elif float(at[2] - gp[2]) > prm.get("relay_guard_tol", 0.0015):
                    why = "landed high"
                gp = np.asarray(at, float)
            if why is None:
                gp = yield from G.touch_off(pilot, gp, q_p, g_open)
                yield from G.close_on_key(pilot, gp, q_p, g_open, prm.get("relay_squeeze", 3.0))
                g_h = pilot.grip_gap
                p_g = np.asarray(gp, float) + pilot.bias
                pilot.bias = np.zeros(3)
                a["pads"] = [round(f, 2) for f in G._finger_forces(pilot)]
                why = "not pinched" if min(a["pads"]) < 0.5 else None
            if why is None:
                up = np.array([p_g[0], p_g[1], z_c])
                lift = segment(p_g, q_p, up, q_p, n_of(float(z_c - p_g[2]), prm.get("relay_v_lift", 0.03)))
                ok, rr, q_f = check_leg(env, pilot, lift, L_o, hand_table=0.0, hand_door=hd_p)
                if not ok:
                    a["why"] = "lift: " + ",".join(rr.get("why", []))
                    rec["fail"] = "fob lift leg"
                    return rec
                h_t = prm.get("relay_test_lift", 0.02)
                p_t = p_g + UP * h_t
                yield from run(segment(p_g, q_p, p_t, q_p, n_of(h_t, 0.01)), g_h)
                a["pads_lift"] = [round(f, 2) for f in G._finger_forces(pilot)]
                fob_up = float(verts(env.keychain["fob"])[:, 2].min()) - TABLE_Z
                a["fob_up_mm"] = round(fob_up * 1e3, 1)
                why = "slipped" if min(a["pads_lift"]) < 0.5 or fob_up < 0.5 * h_t else None
            if why is None:
                held = True
                break
            a["why"] = why
            p_now = np.asarray(pilot.last_p, float) + pilot.bias
            pilot.bias = np.zeros(3)
            pilot._c03_release = True
            for k in range(max(2, int(0.4 / dt))):
                yield pilot.action(p_now, q_p, pilot.gap_now() + (g_open - pilot.gap_now()) * (k + 1) / max(2, int(
                    0.4 / dt)))
            back = segment(p_now, q_p, hover, q_p, n_of(float(np.linalg.norm(hover - p_now)), 0.04))
            ok, rr, _ = check_leg(env, pilot, back, L_o, hand_table=0.0, hand_door=hd_p)
            if not ok:
                a["why_back"] = ",".join(rr.get("why", []))
                rec["fail"] = "fob pick back-up leg"
                return rec
            yield from run(back, g_open)
            p_c, q_c, g_c = hover, q_p, g_open
        if not held:
            rec["fail"] = "fob not held" if r["picks"] and r["picks"][-1].get("why") else "fob pick legs"
            return rec
        yield from run(segment(p_t, q_p, up, q_p, n_of(float(z_c - p_t[2]), prm.get("relay_v_lift", 0.03))), g_h)
        # the parts that came up with the fob (a key off the ring stays on the table): the carried chain
        hang = [t for t, q in parts(env).items() if t != "fob"
                and float(verts(q)[:, 2].min()) - TABLE_Z > prm.get("relay_hang_min", 0.01)]
        r["hanging"] = hang
        if "key1" not in hang:
            rec["fail"] = "key 1 not lifted with the fob"
            return rec
        r["hang_low_mm"] = round(_hanging_low30(env, hang) * 1e3, 1)
        mode = prm.get("relay_mode", "drop")
        gpn = pilot.grasp_now()
        Rw = quat_to_mat(pilot._wrist()[1])
        L_ch = np.concatenate([local_pts(env, pilot)]
                              + [(verts(q) - gpn) @ Rw for t, q in parts(env).items() if t in hang])
        # the site: the first of relay_site + relay_site_offs whose down and lay (predicted from the chain as it
        # hangs: let down until key 1 (drag) or the lowest hanging part (drop) is relay_touch over the table, laid
        # along -relay_tip_dir (drag) or relay_drop_dir) keep the hand relay_part_clear off the keychain parts borne
        # from below (as a rule none: the chain hangs from the fob); with no such site the chain is let go at the
        # lowest height the hand clears them
        H = _samples30([gm for link in env.robot.hand_ent.links for gm in link.geoms], prm.get("relay_sample", 0.002))
        P = {t: _samples30(q.entity.geoms, prm.get("relay_sample", 0.002)) for t, q in parts(env).items() if t != "fob"}
        Lg = (_world30(H) - gpn) @ Rw
        low0 = (float(verts(env.key)[:, 2].min()) - TABLE_Z) if mode == "drag" else _hanging_low30(env, hang)
        fob0 = float(verts(env.keychain["fob"])[:, 2].min()) - TABLE_Z
        tip_dir = prm.get("relay_tip_dir") if mode == "drag" else None
        d_pred = -unit(np.array([*tip_dir, 0.0], float)) if tip_dir is not None else unit(np.asarray(prm.get(
            "relay_drop_dir", (-1.0, 0.0, 0.0)), float))

        def legs_of(s, z_c=z_c, low0=low0, fob0=fob0, d_pred=d_pred, q_p=q_p):
            ov = np.array([s[0], s[1], z_c])
            dz_ = max(0.0, low0 - prm.get("relay_touch", 0.002))
            pd = ov - UP * dz_
            sink = max(0.0, fob0 - dz_ - prm.get("relay_fob_low", 0.008))
            pe = pd + d_pred * prm.get("relay_drag", 0.03) - UP * sink
            return (segment(ov, q_p, pd, q_p, n_of(dz_, prm.get("relay_v_down", 0.02)))
                    + segment(pd, q_p, pe, q_p, n_of(float(np.linalg.norm(pe - pd)),
                                                     prm.get("relay_v_lay", 0.02))))
        on0 = _resting30(env, hang=hang)
        site0 = np.asarray(prm.get("relay_site", (0.34, -0.30)), float)
        site, seen = _site_clear30(legs_of, Lg, P, on0, prm) if on0 else (site0, None)
        r["site"] = {"resting": sorted(on0), "tried": seen,
                     "site": None if site is None else np.round(site, 3).tolist()}
        lay_ok = site is not None
        site = site0 if site is None else site
        over = np.array([site[0], site[1], z_c])
        # the carry turns the hand about the vertical on the way if it must (joint 7, the lag): the first of
        # relay_carry_yaws whose leg passes
        carry, whys = None, []
        for yaw in prm.get("relay_carry_yaws", (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)):
            a_y = math.radians(yaw)
            n_c = max(n_of(float(np.linalg.norm(over - up)), prm.get("relay_v", 0.04), 1.0),
                      int(abs(a_y) / math.radians(prm.get("relay_turn_rate", 25.0)) / dt))
            path = [(up + (over - up) * smooth((k + 1) / n_c),
                     pilot.quat_for(-UP, axis_angle(UP, a_y * smooth((k + 1) / n_c)) @ u)) for k in range(n_c)]
            ok, rr, q_y = check_leg(env, pilot, path, L_ch, hand_table=prm.get("relay_chain_table", 0.01),
                                    hand_door=hd, q_from=q_f, dq_max=prm.get("relay_dq_max", 0.04))
            if ok:
                carry, q_f = path, q_y
                u, q_p = axis_angle(UP, a_y) @ u, path[-1][1]
                r["carry_yaw"] = yaw
                break
            whys.append(f"{yaw:.0f}: " + ",".join(rr.get("why", [])))
        if carry is None:
            r["why"] = "carry: " + "; ".join(whys)
            rec["fail"] = "fob carry leg"
            return rec
        yield from run(carry, g_h)
        for _ in range(int(prm.get("relay_calm", 2.0) / dt)):
            yield pilot.action(over, q_p, g_h)
        r["swing_v"] = round(_speeds30(env)[0], 3)
        if prm.get("relay_mode", "drop") == "drag" and prm.get("relay_tip_dir") is not None:
            # the chain turned about the vertical (the wrist about the grasp point) until key 1's z made level, the
            # way its tip will point once it tips over along -z, is within relay_yaw_tol of relay_tip_dir; the turn
            # either way round (joint 7), the carried chain in the check; calm again after it
            t_w = unit(np.array([*prm["relay_tip_dir"], 0.0], float))
            r["yaw_deg"] = []
            for _ in range(int(prm.get("relay_yaw_tries", 2))):
                _, Rk = key1_pose(env)
                zl = Rk[:, 2] - UP * float(Rk[:, 2] @ UP)
                if float(np.linalg.norm(zl)) < 0.3:
                    break
                ang = math.atan2(float(np.cross(unit(zl), t_w) @ UP), float(unit(zl) @ t_w))
                if abs(ang) < math.radians(prm.get("relay_yaw_tol", 15.0)):
                    break
                turned = None
                for a_t in (ang, ang - math.copysign(2.0 * math.pi, ang)):
                    n_t = max(4, int(abs(a_t) / math.radians(prm.get("relay_yaw_rate", 30.0)) / dt))
                    path = [(over, pilot.quat_for(-UP, axis_angle(UP, a_t * (k + 1) / n_t) @ u)) for k in range(n_t)]
                    ok, rr, q_t = check_leg(env, pilot, path, L_ch, hand_door=hd, q_from=q_f,
                                            hand_table=prm.get("relay_chain_table", 0.01),
                                            dq_max=prm.get("relay_dq_max", 0.04))
                    if ok:
                        turned = (a_t, path, q_t)
                        break
                if turned is None:
                    r["yaw_why"] = ",".join(rr.get("why", []))
                    break
                a_t, path, q_f = turned
                yield from run(path, g_h)
                u = axis_angle(UP, a_t) @ u
                q_p = path[-1][1]
                r["yaw_deg"].append(round(math.degrees(a_t)))
                for _ in range(int(prm.get("relay_calm", 2.0) / dt)):
                    yield pilot.action(over, q_p, g_h)
        # let it down: until key 1 (drag) or the lowest hanging part (drop) is relay_touch over the table, then on
        # down until the fob is relay_fob_low over it, moving relay_drag along d (drag: key 1's -z made level, so it
        # tips onto its back; drop: relay_drop_dir)
        low_now = (float(verts(env.key)[:, 2].min()) - TABLE_Z) if mode == "drag" else _hanging_low30(env, hang)
        r["hang_low_site_mm"] = round(low_now * 1e3, 1)
        dz = max(0.0, low_now - prm.get("relay_touch", 0.002))
        p_dn = over - UP * dz
        down = segment(over, q_p, p_dn, q_p, n_of(dz, prm.get("relay_v_down", 0.02)))
        ok, rr, q_f = check_leg(env, pilot, down, L_o, hand_table=0.01, hand_door=hd, q_from=q_f)
        if not ok:
            r["why"] = "down: " + ",".join(rr.get("why", []))
            rec["fail"] = "fob down leg"
            return rec
        # down and the lay with the hand kept relay_part_clear off the parts borne from below (_run_clear30) and
        # stopped after a step whose hand force passes put_f (the carried chain is not in the clearance: on seed 3 the
        # ring it carried came onto the left frame in the lay, 1.94 N at the peak, the wrist 4.81 N): cut short, the
        # chain is let go where the hand is (its fob's height in the record's "drop")
        Lg = (_world30(H) - pilot.grasp_now()) @ quat_to_mat(pilot._wrist()[1])
        n_sent, stop = yield from _run_clear30(env, pilot, down, g_h, Lg, H, P, prm, hang=hang,
                                               f_stop=prm.get("put_f", 3.0))
        if stop is None and not lay_ok:
            stop = {"why": "no site clears", "step": n_sent, "of": len(down)}
        elif stop is not None:
            stop["why"] = "down"
        p_e = down[n_sent - 1][0] if n_sent else over
        if stop is None:
            if mode == "drag":
                _, Rk = key1_pose(env)
                zl = Rk[:, 2] - UP * float(Rk[:, 2] @ UP)
                r["k1_z_level"] = round(float(np.linalg.norm(zl)), 3)
                d = -unit(zl) if float(np.linalg.norm(zl)) > 0.3 else unit(np.asarray(prm.get("relay_drop_dir",
                                                                                              (-1.0, 0.0, 0.0)), float))
            else:
                d = unit(np.asarray(prm.get("relay_drop_dir", (-1.0, 0.0, 0.0)), float))
            r["d"] = np.round(d, 3).tolist()
            fob_low = float(verts(env.keychain["fob"])[:, 2].min()) - TABLE_Z
            p_l = p_dn + d * prm.get("relay_drag", 0.03) - UP * max(0.0, fob_low - prm.get("relay_fob_low", 0.008))
            lay = segment(p_dn, q_p, p_l, q_p, n_of(float(np.linalg.norm(p_l - p_dn)), prm.get("relay_v_lay",
                                                                                               0.02)))
            ok, rr, q_f = check_leg(env, pilot, lay, L_o, hand_table=0.003, hand_door=hd, q_from=q_f)
            if not ok:
                r["why"] = "lay: " + ",".join(rr.get("why", []))
                rec["fail"] = "fob lay leg"
                return rec
            # the lay's line kept relay_part_clear off the parts borne from below as they lie now, else not laid
            on = _resting30(env, hang=hang)
            near = _near30(P, on)
            line = min(_clear30(np.asarray(pp, float) + pilot.bias + Lg @ quat_to_mat(qq).T, near,
                                prm.get("relay_part_clear", 0.005))[0] for pp, qq in lay[::2])
            if line < prm.get("relay_part_clear", 0.005):
                stop = {"why": "lay line", "line_mm": round(line * 1e3, 1), "resting": sorted(on)}
            else:
                n_lay, stop = yield from _run_clear30(env, pilot, lay, g_h, Lg, H, P, prm, hang=hang,
                                                      f_stop=prm.get("put_f", 3.0))
                if stop is not None:
                    stop["why"] = "lay"
                p_e = lay[n_lay - 1][0] if n_lay else p_dn
            r["k1_after_lay"] = _key1_state30(env, prm)
        # key 1 down face up: the hand on along its tip's heading by relay_lead, the ring pushing it tip first by its
        # bow, the other parts trailing behind the ring, clear of its blade
        lead = prm.get("relay_lead", 0.0)
        _, Rk = key1_pose(env)
        tl = Rk[:, 0] - UP * float(Rk[:, 0] @ UP)
        if stop is None and lead > 0 and float(Rk[2, 2]) > 0.5 and float(np.linalg.norm(tl)) > 0.3:
            p_l = p_e + unit(tl) * lead
            lead_leg = segment(p_e, q_p, p_l, q_p, n_of(lead, prm.get("relay_v_lead", 0.02)))
            ok, rr, q_l = check_leg(env, pilot, lead_leg, L_o, hand_table=0.003, hand_door=hd, q_from=q_f)
            if ok:
                yield from run(lead_leg, g_h)
                p_e, q_f = p_l, q_l
                r["lead_mm"] = round(lead * 1e3)
                r["k1_after_lead"] = _key1_state30(env, prm)
            else:
                r["lead_why"] = ",".join(rr.get("why", []))
        if stop is None and prm.get("relay_pull", 0.0) > 0:
            p_e, q_f, r["pull"] = yield from _pull30(env, pilot, p_e, q_p, g_h, L_o, q_f, H, P, prm, hang=hang)
        if stop is not None:
            # let go short of the lay: the fob's and key 1's lowest points over the table where it is let go; q_f
            # (the planned leg's end) is not where the arm stopped, so the rise is checked from the measured joints
            q_f = None
            stop.update({"t": round(float(np1(env._ep_steps)[0]) * env.SIM_DT, 2),
                         "fob_low_mm": round((float(verts(env.keychain["fob"])[:, 2].min()) - TABLE_Z) * 1e3, 1),
                         "k1_low_mm": round((float(verts(env.key)[:, 2].min()) - TABLE_Z) * 1e3, 1)})
            r["drop"] = stop
        pilot._c03_release = True
        for k in range(max(2, int(0.4 / dt))):
            yield pilot.action(p_e, q_p, g_h + (g_open - g_h) * smooth((k + 1) / max(2, int(0.4 / dt))))
        p_up = p_e + UP * prm.get("relay_rise", 0.06)
        rise = segment(p_e, q_p, p_up, q_p, n_of(float(p_up[2] - p_e[2]), 0.04))
        ok, rr, _ = check_leg(env, pilot, rise, L_o, hand_table=0.0, hand_door=hd, q_from=q_f)
        if not ok:
            r["why"] = "rise: " + ",".join(rr.get("why", []))
            rec["fail"] = "rise leg after the lay"
            return rec
        yield from run(rise, g_open)
        p_c, q_c, g_c = p_up, q_p, g_open
    # the last lay's cause (seed 14: 4 lays face up in front_box, none free)
    last = rec["tries"][-1]
    flat = last["face_up"] or (bool(prm.get("d_mirror")) and last["z_up"] < -prm.get("face_up_z", 0.85))
    why = "flat in front_box but not free" if "free" in last else ("out of front_box" if flat else "not flat")
    rec["fail"] = "key 1 %s after %d re-lays" % (why, n_max)
    return rec
