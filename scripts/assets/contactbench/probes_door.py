"""Probes of the door family (``lock_module``, ``door``, keys) in Genesis 0.4.3, mirroring ContactBench's checks.

Each probe builds a small scene (the asset, no robot), drives it the way ContactBench's ``run_probe`` does and returns
the measured curve and its summary numbers; ``tests/contactbench/test_door.py`` compares them with ContactBench's
model.

    lock_plug       lock module alone: a probe motor turns the plug at 60 deg/s from rest 3 deg past its stop and
                    back (ContactBench ``lock_module.run_probe``): rack ratio, stop, jamb clearance, friction torque
    door            the door's probe (ContactBench ``door.run_probe``): 1.5 N.m opening torque at the hinge with both
                    bolts thrown, with the deadbolt alone (knob turned), unlocked (plug turned), let fall shut, relocked
    door_law        both modules parked, the hinge driven to 60 deg and back at 10 deg/s: the holding torque vs the
                    weight moment of the print masses (CAD centres of mass), the hinge damping from the two strokes
    door_unlatch    bolt hold and release (``--bolt latch | deadbolt``): the leaf pulled open with the other module
                    parked, the bolt's spindle (knob / plug) turned slowly; the spindle angle at which the leaf comes
                    free vs ContactBench's jamb-clear angle
    key_insert      a free key pushed down the keyway on a soft slide: key 1 goes in to the floor, keys 2 / 3 stop
                    at the plug face
    key_turn        key 1 seated in the keyway and turned by a probe motor: the plug follows through contact, the
                    deadbolt retracts, the friction torque reads as in ``lock_plug`` and the lost motion between key
                    and plug is the blade's CAD play in the keyway
    door_key        ContactBench's key task (task 27) with a free key 1 seated in the door's lock (doorknob parked):
                    the lock probe holds, the key turns the plug until the deadbolt is 0.3 mm past the jamb, the key
                    is withdrawn, and the leaf must lift >= 5 deg under the same 1.5 N.m
    settle          every door variant loads and settles (finite, at rest, bolts thrown); ``--variant all`` (with
                    ``--shard i/n``) or a comma-separated list runs several in one process

    python -m scripts.assets.contactbench.probes_door lock_plug --variant u180 --dt 1e-3
    python -m scripts.assets.contactbench.probes_door door --variant s5-u60-knob1d55-u90 --dt 2e-3
    python -m scripts.assets.contactbench.probes_door settle --variant all --shard 0/8 --dt 2e-3

Results go to ``outputs/contactbench/probes/door/<probe>_<variant>_<dt>.{csv,json}`` under the repo (``--out`` to
change); ``python -m scripts.assets.contactbench.probes_door summary`` tabulates every saved result against its reference
(``summary.csv`` / ``summary.json``).  CPU backend by default.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dexsuite.utils import contactbench as cb  # noqa: E402
from scripts.assets.contactbench import probes as P  # noqa: E402

OUT = REPO / "outputs" / "contactbench" / "probes" / "door"
MM = 1e-3

# ContactBench's probe motor (``_door_parts.SpinDriver``): a stiff position drive turning the spindle at a set speed
MOTOR_KP, MOTOR_KV = 50.0, 0.6


def ramp(t: float, t0: float, t1: float, a: float, b: float) -> tuple[float, float]:
    """a -> b linearly over [t0, t1] (held outside): value and rate."""
    if t <= t0:
        return a, 0.0
    if t >= t1:
        return b, 0.0
    return a + (b - a) * (t - t0) / (t1 - t0), (b - a) / (t1 - t0)


def fit_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return float("nan"), float("nan"), float("nan")
    A = np.column_stack([np.ones_like(x), x])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(c[0]), float(c[1]), float(np.sqrt(np.mean((A @ c - y) ** 2)))


def _dof(entity, joint: str) -> int:
    return entity.get_joint(joint).dofs_idx_local[0]


def _q(entity, dofs) -> np.ndarray:
    return entity.get_dofs_position(dofs).cpu().numpy().astype(float)


def drive_force(entity, dof: int) -> float:
    """The PD force the next step applies: read BEFORE ``scene.step()``.  Genesis's ``get_dofs_control_force``
    evaluates the PD law on the current state, so read after the step it is off by kp * qdot * dt (0.05 N.m at
    60 deg/s, 1 ms: more than a lock's friction), the same correction ContactBench makes in ``SpinDriver.torque``."""
    return float(entity.get_dofs_control_force([dof]).cpu().numpy()[0])


# ── lock module: ContactBench lock_module.run_probe ───────────────────────────────────────────────────────────────
LOCK_SPEED = np.deg2rad(60.0)
LOCK_OVERDRIVE = np.deg2rad(3.0)


def lock_plug(variant: str = "u90", dt: float = 1e-3, backend: str = "cpu", speed: float = LOCK_SPEED,
              kp: float = MOTOR_KP, kv: float = MOTOR_KV, every: float = 0.002) -> dict:
    """The probe motor (a position + velocity drive on the plug dof, ContactBench's 50 N.m/rad, 0.6 N.m.s/rad) turns
    the plug at ``speed`` from rest to 3 deg past the stop, holds 0.4 s and turns it back; the drive torque is the
    torque the mechanism needs (a wrist F/T reading for a robot turning the key)."""
    gs = P.init(backend)
    v = cb.variant("lock_module", variant)
    prm = v.params
    scene = P.make_scene(gs, dt)
    mod = scene.add_entity(cb.morph(v))
    scene.build()
    pdof, bdof = _dof(mod, v.joints["plug"]), _dof(mod, v.joints["deadbolt"])
    mod.set_dofs_kp([kp], [pdof])
    mod.set_dofs_kv([kv], [pdof])
    stop = prm["stop_rad"]
    r = prm["travel_per_rad_mm"] * MM
    a_end = -(stop + LOCK_OVERDRIVE)
    t0, t1 = 0.3, 0.3 + abs(a_end) / speed
    t2, t3 = t1 + 0.4, t1 + 0.4 + abs(a_end) / speed
    t_end = t3 + 0.4
    n = int(round(t_end / dt))
    k_every = max(1, int(round(every / dt)))
    rows = []
    wall0 = time.time()
    for i in range(n):
        t = (i + 1) * dt
        tgt, vel = ramp(t, t0, t1, 0.0, a_end) if t < t2 else ramp(t, t2, t3, a_end, 0.0)
        mod.control_dofs_position_velocity([tgt], [vel], [pdof])
        rec = i % k_every == 0 or i == n - 1
        if rec:
            tau = drive_force(mod, pdof)
        scene.step()
        if rec:
            q = _q(mod, [pdof, bdof])
            rows.append((t, tgt, q[0], q[1], tau))
    wall = time.time() - wall0
    a = np.array(rows)
    t = a[:, 0]
    th, x, tau = -a[:, 2], a[:, 3], -a[:, 4]
    opening = (t > t0 + 0.15) & (t < t1)
    closing = (t > t2 + 0.15) & (t < t3)
    inner = (th > np.deg2rad(5.0)) & (th < stop - np.deg2rad(5.0))
    _, ratio, ratio_rms = fit_line(th[opening & inner], x[opening & inner])
    t_open = float(np.median(tau[opening & inner]))
    t_close = float(np.median(tau[closing & inner]))
    fric = 0.5 * (t_open - t_close)
    th_stop = float(th[opening | ((t >= t1) & (t < t2))].max())
    x_max = float(x.max())
    clear = np.where(x >= prm["jamb_clear_mm"] * MM)[0]
    clear_deg = float(np.degrees(th[clear[0]])) if len(clear) else float("nan")
    expect_fric = prm["friction_N"] * r
    # equality slip: the deadbolt against -r * plug over the strokes
    slip = x - r * th
    out = {"probe": "lock_plug", "variant": v.name, "dt": dt, "speed_deg_s": float(np.degrees(speed)),
           "motor_kp": kp, "motor_kv": kv, "steps": n, "ms_per_step": round(1e3 * wall / n, 3),
           "deadbolt_mm_per_rad": ratio / MM, "travel_per_rad_mm": r / MM, "ratio_fit_rms_mm": ratio_rms / MM,
           "stop_deg": float(np.degrees(th_stop)), "stop_cad_deg": float(np.degrees(stop)),
           "deadbolt_travel_max_mm": x_max / MM, "deadbolt_clears_jamb_at_deg": clear_deg,
           "jamb_clear_cad_deg": prm["jamb_clear_deg"],
           "friction_torque_Nm": fric, "expected_friction_torque_Nm": expect_fric,
           "torque_opening_Nm": t_open, "torque_closing_Nm": t_close,
           "gear_slip_max_mm": float(np.abs(slip[opening | closing]).max()) / MM,
           "final_plug_deg": float(np.degrees(th[-1])), "final_deadbolt_mm": float(x[-1]) / MM,
           "finite": bool(np.isfinite(a).all())}
    out["checks"] = {
        "gear_ratio": abs(ratio - r) / r < 0.02,
        "stop": abs(th_stop - stop) < np.deg2rad(1.5),
        "deadbolt_clears_jamb": x_max >= prm["jamb_clear_mm"] * MM,
        "friction_torque": abs(fric - expect_fric) < 0.3 * expect_fric + 0.002,
        "returns_to_rest": abs(float(np.degrees(th[-1]))) < 1.0 and abs(float(x[-1])) < 0.3 * MM,
        "finite": out["finite"]}
    out["checks"] = {k: bool(c) for k, c in out["checks"].items()}
    out["pass"] = bool(all(out["checks"].values()))
    out["curve_header"] = "t,target_rad,plug_rad,deadbolt_m,drive_torque_Nm"
    out["curve"] = a
    return out


# ── door: variants and runtime states ──────────────────────────────────────────────────────────────────────────────
LOCK_TOKENS = cb.DOOR_LOCK_TOKENS
door_variant = cb.door              # moved to dexsuite/utils/contactbench.py (the tasks use them)
door_variants = cb.door_configurations
park = cb.park


def _door_scene(gs, v: cb.Variant, dt: float, extra=None):
    scene = P.make_scene(gs, dt, gravity=True)
    ent = scene.add_entity(cb.morph(v))
    others = [scene.add_entity(m) for m in (extra or [])]
    scene.build()
    cb.apply_dof_forces(ent, v)
    return scene, ent, others


def free_play_deg(v: cb.Variant) -> dict:
    """Leaf rotation before each thrown bolt touches its pocket roof (CAD): roof gap / lever arm at the bolt tip."""
    info = v.entry["info"]
    _, yh, zh = info["hinge_point"]
    lat = np.asarray(info["knob_module"]["latch_tip_rest"])            # door frame (leaf at rest)
    lat_top = 24.0 * MM                                                # latch top face at rest (CAD, flush with roof)
    roof_l = (v.entry["info"]["pockets_cad_mm"]["latch"][1][2] + v.params["latch_roof_raise_mm"]) * MM
    pose = np.asarray(info["lock_module"]["pose"])
    blo, bhi = (np.asarray(x) * MM for x in info["lock_module"]["deadbolt_bolt_cad_mm"])
    bolt_top = (pose @ np.append(bhi, 1.0))[2]
    roof_d = v.entry["info"]["pockets_cad_mm"]["deadbolt"][1][2] * MM
    tip_d = np.asarray(info["lock_module"]["deadbolt_tip_rest"])
    return {"latch": float(np.degrees((roof_l - lat_top) / (yh - lat[1]))),
            "deadbolt": float(np.degrees((roof_d - bolt_top) / (yh - tip_d[1])))}


# ── door: ContactBench door.run_probe ──────────────────────────────────────────────────────────────────────────────
DOOR_PROBE_NM = 1.5
DOOR_LOCK_LIMIT_DEG = 0.6
DOOR_OPEN_MIN_DEG, DOOR_OPEN_STOP_DEG = 10.0, 15.0
KNOB_SPEED, PLUG_SPEED = np.deg2rad(60.0), np.deg2rad(120.0)


def door(variant: str | None = None, dt: float = 1e-3, backend: str = "cpu", every: float = 0.002) -> dict:
    """ContactBench's door probe: an opening torque of 1.5 N.m (about 3x the leaf's weight moment) at the hinge
    with both bolts thrown, again after a probe motor has turned the knob to its stop (the deadbolt alone must
    hold), then after a second one has turned the plug to its stop (the leaf must lift >= 10 deg; the torque goes
    off at 15 deg); the leaf falls shut, the motors turn back, and the same torque must not move it."""
    gs = P.init(backend)
    v = door_variant(variant)
    scene, ent, _ = _door_scene(gs, v, dt)
    J = v.joints
    hd, kd, ld, pd, bd = (_dof(ent, J[r]) for r in ("hinge", "knob", "latch", "plug", "deadbolt"))
    for d in (kd, pd):
        ent.set_dofs_kp([MOTOR_KP], [d])
        ent.set_dofs_kv([MOTOR_KV], [d])
    stop_k = v.params["doorknob_module"]["stop_rad"]
    stop_l = v.params["lock_module"]["stop_rad"]
    k_end, p_end = -(stop_k + np.deg2rad(2.0)), -(stop_l + np.deg2rad(2.0))
    t_lock = (0.3, 0.8)
    t_k = (0.9, 0.9 + abs(k_end) / KNOB_SPEED)
    t_dead = (t_k[1] + 0.2, t_k[1] + 0.7)
    t_p = (t_dead[1] + 0.1, t_dead[1] + 0.1 + abs(p_end) / PLUG_SPEED)
    t_open = (t_p[1] + 0.2, t_p[1] + 1.4)
    t_shut = (t_open[1], t_open[1] + 1.2)
    t_back = (t_shut[1], t_shut[1] + max(abs(k_end) / KNOB_SPEED, abs(p_end) / PLUG_SPEED))
    t_relock = (t_back[1] + 0.3, t_back[1] + 0.8)
    t_end = t_relock[1] + 0.2

    def k_tgt(t):
        return ramp(t, *t_k, 0.0, k_end) if t < t_back[0] else ramp(t, *t_back, k_end, 0.0)

    def p_tgt(t):
        return ramp(t, *t_p, 0.0, p_end) if t < t_back[0] else ramp(t, *t_back, p_end, 0.0)

    n = int(round(t_end / dt))
    k_every = max(1, int(round(every / dt)))
    open_on, rows = True, []
    wall0 = time.time()
    for i in range(n):
        t = (i + 1) * dt
        th = -float(_q(ent, [hd])[0])
        tau = -DOOR_PROBE_NM if any(a <= t < b for a, b in (t_lock, t_dead, t_relock)) else 0.0
        if t_open[0] <= t < t_open[1] and open_on:
            if np.degrees(th) >= DOOR_OPEN_STOP_DEG:
                open_on = False
            else:
                tau = -DOOR_PROBE_NM
        ent.control_dofs_force([tau], [hd])
        if t >= t_k[0]:                       # the knob motor takes over from the spring preload
            ent.control_dofs_position_velocity(*map(lambda x: [x], k_tgt(t)), [kd])
        ent.control_dofs_position_velocity(*map(lambda x: [x], p_tgt(t)), [pd])
        scene.step()
        if i % k_every == 0 or i == n - 1:
            q = _q(ent, [hd, kd, ld, pd, bd])
            rows.append((t, np.degrees(-q[0]), q[1], q[2], q[3], q[4], tau))
    wall = time.time() - wall0
    a = np.array(rows)
    t = a[:, 0]

    def peak(win):
        m = (t >= win[0]) & (t < win[1] + 0.1)
        return float(np.abs(a[m, 1]).max())

    win_open = (t >= t_open[0]) & (t < t_open[1])
    fp = free_play_deg(v)
    out = {"probe": "door", "variant": v.name, "dt": dt, "steps": n, "ms_per_step": round(1e3 * wall / n, 3),
           "probe_torque_Nm": DOOR_PROBE_NM, "leaf_weight_moment_Nm": v.params["leaf_weight_moment_Nm"],
           "locked_both_bolts_deg": peak(t_lock), "locked_deadbolt_only_deg": peak(t_dead),
           "opened_unlocked_deg": float(a[win_open, 1].max()),
           "shut_after_release_deg": float(np.abs(a[(t >= t_shut[1] - 0.3) & (t < t_shut[1]), 1]).max()),
           "relocked_deg": peak(t_relock),
           "free_play_latch_deg": fp["latch"], "free_play_deadbolt_deg": fp["deadbolt"],
           "latch_retracted_at_open_mm": float(a[win_open, 3].min()) / MM,
           "deadbolt_retracted_at_open_mm": float(a[win_open, 5].min()) / MM,
           "final_latch_mm": float(a[-1, 3]) / MM, "final_deadbolt_mm": float(a[-1, 5]) / MM,
           "schedule_s": {"lock": t_lock, "knob": t_k, "deadbolt_only": t_dead, "plug": t_p, "open": t_open,
                          "shut": t_shut, "back": t_back, "relock": t_relock},
           "finite": bool(np.isfinite(a).all())}
    out["checks"] = {"locked_both_bolts": out["locked_both_bolts_deg"] < DOOR_LOCK_LIMIT_DEG,
                     "locked_by_deadbolt_alone": out["locked_deadbolt_only_deg"] < DOOR_LOCK_LIMIT_DEG,
                     "opens_when_unlocked": out["opened_unlocked_deg"] >= DOOR_OPEN_MIN_DEG,
                     "falls_shut": out["shut_after_release_deg"] < 1.0,
                     "relocked": out["relocked_deg"] < DOOR_LOCK_LIMIT_DEG, "finite": out["finite"]}
    out["pass"] = bool(all(out["checks"].values()))
    out["curve_header"] = "t,leaf_deg,knob_rad,latch_m,plug_rad,deadbolt_m,hinge_torque_Nm"
    out["curve"] = a
    return out


# ── door: the hinge law without contact ───────────────────────────────────────────────────────────────────────────
def weight_moment_model(v: cb.Variant, parked: tuple[str, ...] = ("lock", "doorknob")):
    """Gravity torque about the hinge (closing positive) vs the opening angle, from the kit's CAD and print masses
    (independent of the MJCF writer): every body of the leaf's tree at uniform density per body (ContactBench's
    ``set_body_mass``), the parked bolts at their stops.  Returns (W(theta) function, {body: (mass, com)})."""
    from scripts.assets.contactbench import kit as K
    from scripts.assets.contactbench.mechanisms import door as D, doorknob_module as DK

    kit = K.load_kit()
    dk, lk, da = kit["doorknob-module"], kit["lock-module"], kit["door"]
    kc = v.entry["modules"]["doorknob-module"]["choice"]
    lc = v.entry["modules"]["lock-module"]["choice"]
    kp = {p.name: p for p in dk.parts(kc)}
    lp = {p.name: p for p in lk.parts(lc)}
    knob_T = np.eye(4)
    knob_T[:3, 3] = np.asarray(D.KNOB_OFFSET_MM) * MM
    LT = D.LOCK_MODULE_T

    def com_of(meshes):
        vols = [abs(m.volume) for m in meshes]
        return sum(m.center_mass * vv for m, vv in zip(meshes, vols, strict=True)) / sum(vols)

    def placed(p, T):
        m = p.mesh().copy()
        m.apply_transform(T)
        return m

    bodies = {}
    leaf_parts = [(da, da.part("door"), np.eye(4))]
    leaf_parts += [(dk, p, knob_T) for n, p in kp.items()
                   if n.startswith(("doorknob_module_bottom", "doorknob_module_top", "doorknob_module_spring"))]
    leaf_parts += [(lk, p, LT) for n, p in lp.items() if n in ("lock_bottom", "lock_top", "lock_friction_spring")]
    bodies["leaf"] = (sum(kit.part_mass(a, p) for a, p, _ in leaf_parts),
                      com_of([placed(p, T) for _, p, T in leaf_parts]))
    grip = next(p for n, p in kp.items() if n.startswith(("doorknob_1", "doorknob_2", "door_handle")))
    gear = next(p for n, p in kp.items() if n.startswith("doorknob_module_gear"))
    latch = next(p for n, p in kp.items() if n.startswith("doorknob_module_latch"))
    plug = next(p for n, p in lp.items() if n.startswith("gear_"))
    bolt = next(p for n, p in lp.items() if n.startswith("deadbolt_"))
    prm_k, prm_l = v.params["doorknob_module"], v.params["lock_module"]
    s_l = prm_k["stop_rad"] * prm_k["pitch_radius_mm"] * MM if "doorknob" in parked else 0.0
    s_b = prm_l["stop_rad"] * prm_l["travel_per_rad_mm"] * MM if "lock" in parked else 0.0
    latch_T = knob_T.copy()
    latch_T[:3, 3] += np.asarray(DK.LATCH_REST_MM) * MM + np.array([0.0, s_l, 0.0])
    bolt_T = LT @ np.array([[1, 0, 0, -s_b], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    bodies["knob"] = (kit.part_mass(dk, grip) + kit.part_mass(dk, gear), com_of([placed(grip, knob_T),
                                                                               placed(gear, knob_T)]))
    bodies["latch"] = (kit.part_mass(dk, latch), com_of([placed(latch, latch_T)]))
    bodies["plug"] = (kit.part_mass(lk, plug), com_of([placed(plug, LT)]))
    bodies["deadbolt"] = (kit.part_mass(lk, bolt), com_of([placed(bolt, bolt_T)]))
    yh, zh = v.entry["info"]["hinge_point"][1:]
    g = 9.81

    def W(theta):
        theta = np.asarray(theta, float)
        tot = 0.0
        for m, c in bodies.values():
            dy, dz = c[1] - yh, c[2] - zh
            ry = dy * np.cos(theta) - dz * np.sin(theta)       # rotated about +x by theta
            tot = tot + (-m * g * ry)                           # torque about +x of -m g z at lever ry
        return tot

    return W, {k: (float(m), np.asarray(c).tolist()) for k, (m, c) in bodies.items()}


def door_law(variant: str | None = None, dt: float = 1e-3, backend: str = "cpu", speed_deg: float = 10.0,
             open_deg: float = 60.0, kp: float = 300.0, kv: float = 3.0, every: float = 0.004) -> dict:
    """The hinge without contact (both modules parked, bolts withdrawn): a stiff position drive lifts the leaf from
    shut to ``open_deg`` and back at ``speed_deg``/s.  The mean of the two strokes' drive torques at the same angle is
    the gravity torque (velocity terms cancel), half their difference the hinge damping; compared with the weight
    moment computed from the CAD and print masses (``weight_moment_model``)."""
    gs = P.init(backend)
    v = door_variant(variant)
    scene, ent, _ = _door_scene(gs, v, dt)
    park(ent, v, "lock")
    park(ent, v, "doorknob")
    hd = _dof(ent, v.joints["hinge"])
    ent.set_dofs_kp([kp], [hd])
    ent.set_dofs_kv([kv], [hd])
    w = np.deg2rad(speed_deg)
    a_end = -np.deg2rad(open_deg)
    t0, t1 = 0.3, 0.3 + abs(a_end) / w
    t2, t3 = t1 + 0.5, t1 + 0.5 + abs(a_end) / w
    n = int(round((t3 + 0.3) / dt))
    k_every = max(1, int(round(every / dt)))
    rows = []
    for i in range(n):
        t = (i + 1) * dt
        tgt, vel = ramp(t, t0, t1, 0.0, a_end) if t < t2 else ramp(t, t2, t3, a_end, 0.0)
        ent.control_dofs_position_velocity([tgt], [vel], [hd])
        rec = i % k_every == 0
        if rec:
            f = drive_force(ent, hd)
        scene.step()
        if rec:
            rows.append((t, tgt, float(_q(ent, [hd])[0]), f))
    a = np.array(rows)
    t, th, f = a[:, 0], a[:, 2], a[:, 3]
    op = (t > t0 + 0.3) & (t < t1 - 0.1)
    cl = (t > t2 + 0.3) & (t < t3 - 0.1)
    grid = np.linspace(np.deg2rad(5.0), np.deg2rad(open_deg - 5.0), 23)
    oi = np.argsort(-th[op])
    ci = np.argsort(-th[cl])
    f_op = np.interp(grid, -th[op][oi], -f[op][oi])           # opening torque magnitude needed (closing positive)
    f_cl = np.interp(grid, -th[cl][ci], -f[cl][ci])
    hold = 0.5 * (f_op + f_cl)
    damp = 0.5 * (f_op - f_cl) / w
    W, bodies = weight_moment_model(v)
    ref = W(-grid)
    err = (hold - ref) / ref
    out = {"probe": "door_law", "variant": v.name, "dt": dt, "speed_deg_s": speed_deg,
           "weight_moment_shut_model_Nm": float(W(0.0)), "weight_moment_shut_manifest_Nm":
               v.params["leaf_weight_moment_Nm"], "bodies_model": bodies,
           "hold_torque_Nm_at": {f"{np.degrees(g):.0f}": float(h) for g, h in zip(grid[::4], hold[::4], strict=True)},
           "model_torque_Nm_at": {f"{np.degrees(g):.0f}": float(r) for g, r in zip(grid[::4], ref[::4], strict=True)},
           "weight_moment_rel_err_max": float(np.abs(err).max()), "weight_moment_rel_err_rms":
               float(np.sqrt(np.mean(err ** 2))),
           "hinge_damping_fit": float(np.median(damp)), "hinge_damping": v.params["hinge_kd"],
           "finite": bool(np.isfinite(a).all())}
    out["checks"] = {"weight_moment": out["weight_moment_rel_err_max"] < 0.03,
                     "hinge_damping": abs(out["hinge_damping_fit"] - out["hinge_damping"]) < 0.1 * out["hinge_damping"],
                     "finite": out["finite"]}
    out["pass"] = bool(all(out["checks"].values()))
    out["curve_header"] = "t,target_rad,hinge_rad,drive_torque_Nm"
    out["curve"] = a
    return out


# ── door: a bolt holding the pulled leaf, and the spindle angle that frees it ───────────────────────────────────────
def door_unlatch(variant: str | None = None, dt: float = 1e-3, backend: str = "cpu", bolt: str = "latch",
                 speed_deg: float = 10.0, pull: float = DOOR_PROBE_NM, every: float = 0.002) -> dict:
    """One bolt thrown, the other module parked: the leaf is pulled open with ``pull`` (1.5 N.m: ContactBench's lock
    probe torque, the leaf held by that bolt alone), then a probe motor turns the bolt's spindle (knob for the latch,
    plug for the deadbolt) at ``speed_deg``/s.  The spindle angle at which the leaf comes free (passes 1 deg) is
    compared with ContactBench's jamb-clear angle (the bolt tip past the jamb face)."""
    gs = P.init(backend)
    v = door_variant(variant)
    scene, ent, _ = _door_scene(gs, v, dt)
    park(ent, v, "lock" if bolt == "latch" else "doorknob")
    J = v.joints
    hd = _dof(ent, J["hinge"])
    sd = _dof(ent, J["knob"] if bolt == "latch" else J["plug"])
    xd = _dof(ent, J["latch"] if bolt == "latch" else J["deadbolt"])
    ent.set_dofs_kp([MOTOR_KP], [sd])
    ent.set_dofs_kv([MOTOR_KV], [sd])
    mprm = v.params["doorknob_module" if bolt == "latch" else "lock_module"]
    stop = mprm["stop_rad"]
    a_end = -(stop + np.deg2rad(2.0))
    w = np.deg2rad(speed_deg)
    t_pull, t_turn = 0.2, 0.7
    t_turn1 = t_turn + abs(a_end) / w
    n = int(round((t_turn1 + 0.3) / dt))
    k_every = max(1, int(round(every / dt)))
    rows, free_t = [], None
    for i in range(n):
        t = (i + 1) * dt
        ent.control_dofs_force([-pull if t >= t_pull else 0.0], [hd])
        if t >= t_turn:
            tgt, vel = ramp(t, t_turn, t_turn1, 0.0, a_end)
            ent.control_dofs_position_velocity([tgt], [vel], [sd])
        scene.step()
        if i % k_every == 0 or i == n - 1:
            q = _q(ent, [hd, sd, xd])
            rows.append((t, np.degrees(-q[0]), np.degrees(-q[1]), q[2]))
            if free_t is None and rows[-1][1] > 1.0:
                free_t = t
        if free_t is not None and t > free_t + 0.3:
            break
    a = np.array(rows)
    t = a[:, 0]
    held = (t > t_pull + 0.2) & (t < t_turn)
    k = np.where(a[:, 1] > 1.0)[0]
    out = {"probe": "door_unlatch", "variant": v.name, "dt": dt, "bolt": bolt, "pull_Nm": pull,
           "speed_deg_s": speed_deg, "held_deg": float(np.abs(a[held, 1]).max()),
           "free_play_deg": free_play_deg(v)[bolt],
           "spindle_deg_at_free": float(a[k[0], 2]) if len(k) else float("nan"),
           "bolt_retracted_mm_at_free": float(a[k[0], 3]) / MM if len(k) else float("nan"),
           "jamb_clear_deg": mprm["jamb_clear_deg"], "jamb_clear_mm": (15.24 if bolt == "latch" else 24.49),
           "engagement_mm": v.entry["info"]["latch_engagement_mm" if bolt == "latch" else "deadbolt_engagement_mm"],
           "finite": bool(np.isfinite(a).all())}
    # the bolt's lead over the gear law at that moment (the gear equality's slip under the spring / cam forces)
    r_mm = mprm.get("pitch_radius_mm") or mprm["travel_per_rad_mm"]
    out["gear_slip_mm_at_free"] = out["bolt_retracted_mm_at_free"] - r_mm * np.deg2rad(out["spindle_deg_at_free"])
    out["checks"] = {"holds": out["held_deg"] < DOOR_LOCK_LIMIT_DEG,
                     "frees_at_jamb_clear": abs(out["spindle_deg_at_free"] - out["jamb_clear_deg"])
                     < 0.03 * out["jamb_clear_deg"], "finite": out["finite"]}
    out["pass"] = bool(all(out["checks"].values()))
    out["curve_header"] = "t,leaf_deg,spindle_deg,bolt_m"
    out["curve"] = a
    return out


# ── keys in the keyway ─────────────────────────────────────────────────────────────────────────────────────────────
KEY_SPIN_ARMATURE = 1.0e-3          # conditioning of the key's spin drive (the 1.4 g key alone: omega dt >> 1)
KEY_CARRIAGE_KG = 0.005             # the probe carriage under the key (its slide carries carriage + key)


def key_probe_xml(path: Path, key: str, pos, quat, spin_kv: float = 0.0, slide_range=(-0.02, 0.05)) -> Path:
    """A key on a probe carriage: the key file's body (its geoms and inertial) under a slide ``key_slide`` along the
    key's +x (tip first, into the keyway) and a hinge ``key_spin`` about that line through the body origin (on the plug
    axis when the key sits as ``lock_module.key_pose_cad``), oriented as the plug's axis."""
    import xml.etree.ElementTree as ET

    v = cb.variant(key.replace("-", "_"))
    src = v.file()
    root = ET.parse(src).getroot()
    meshdir = (src.parent / root.find("compiler").get("meshdir", "meshes")).resolve()
    body = root.find("worldbody").find("body")
    out = ET.Element("mujoco", model=f"probe_{key}")
    ET.SubElement(out, "compiler", angle="radian", meshdir=str(meshdir), inertiafromgeom="false",
                  autolimits="true")
    asset = ET.SubElement(out, "asset")
    for m in root.find("asset").findall("mesh"):
        asset.append(m)
    wb = ET.SubElement(out, "worldbody")
    fmt = lambda x: " ".join(f"{float(c):.9g}" for c in x)  # noqa: E731
    car = ET.SubElement(wb, "body", name="key_carriage", pos=fmt(pos), quat=fmt(quat))
    ET.SubElement(car, "joint", name="key_slide", type="slide", axis="1 0 0", range=fmt(slide_range))
    ET.SubElement(car, "inertial", pos="0 0 0", mass=f"{KEY_CARRIAGE_KG:g}", diaginertia="1e-7 1e-7 1e-7")
    kb = ET.SubElement(car, "body", name="key")
    # the spin axis is the key's -x = the plug's +z: key and plug angles share their sign (negative retracts)
    ET.SubElement(kb, "joint", name="key_spin", type="hinge", axis="-1 0 0", armature=f"{KEY_SPIN_ARMATURE:g}",
                  damping=f"{spin_kv:g}")
    for child in body:
        if child.tag in ("inertial", "geom"):
            kb.append(child)
    path.write_text(ET.tostring(out, encoding="unicode"))
    return path


def _scratch() -> Path:
    """A fresh directory for a probe's generated MJCF (under ``OUT/tmp``; removed with ``_drop`` after the build)."""
    (OUT / "tmp").mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="cb_key_", dir=OUT / "tmp"))


def _drop(tmp: Path) -> None:
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)


def _key_start(key: str, depth: float):
    """Body pose (lock module frame) of ``key`` at insertion ``depth`` (0: key 1's tip at the plug face)."""
    from scripts.assets.contactbench.mechanisms import lock_module as LM

    kv = cb.variant(key.replace("-", "_"))
    origin = np.asarray(next(iter(kv.entry["bodies"].values()))["origin_cad"], float)
    T = LM.key_pose_cad(depth)
    pos = T[:3, :3] @ origin + T[:3, 3]
    from scripts.assets.contactbench.mjcf import quat_from_matrix

    return pos, quat_from_matrix(T[:3, :3]), T


def _key_tip_x(key: str) -> float:
    kv = cb.variant(key.replace("-", "_"))
    b = next(iter(kv.entry["bodies"].values()))
    return float(np.asarray(b["origin_cad"])[0] + np.asarray(b["bounds"])[1][0])


def key_insert(variant: str = "u90", dt: float = 1e-3, backend: str = "cpu", key: str = "key-1",
               speed: float = 0.010, push: float = 2.0, start_mm: float = -2.0, every: float = 0.002) -> dict:
    """A key, aligned with the keyway (``lock_module.key_pose_cad``) 2 mm above the plug face, pushed down the plug
    axis at ``speed`` by a drive capped at ``push`` newtons, its spin about the axis free: key 1 must go in to the
    keyway floor (25.5 mm, the seat), keys 2 and 3 must stop at the plug face (their blades are 0.66-1.08 mm too big
    for the keyway in every orientation, CAD)."""
    from scripts.assets.contactbench.mechanisms import lock_module as LM

    gs = P.init(backend)
    v = cb.variant("lock_module", variant)
    pos, quat, _ = _key_start(key, start_mm * MM)
    tmp = _scratch()
    scene = P.make_scene(gs, dt, gravity=True)
    mod = scene.add_entity(cb.morph(v))
    kent = scene.add_entity(gs.morphs.MJCF(file=str(key_probe_xml(tmp / "key.xml", key, pos, quat, spin_kv=1e-4))))
    scene.build()
    _drop(tmp)
    cb.stiffen(kent)
    sd, rd = _dof(kent, "key_slide"), _dof(kent, "key_spin")
    kent.set_dofs_kp([400.0], [sd])
    kent.set_dofs_kv([3.0], [sd])
    kent.set_dofs_force_range([-push], [push], [sd])
    pdof = _dof(mod, v.joints["plug"])
    travel = (LM.KEY_SEAT_MM - start_mm + 3.0) * MM
    t0, t1 = 0.2, 0.2 + travel / speed
    n = int(round((t1 + 0.3) / dt))
    k_every = max(1, int(round(every / dt)))
    rows = []
    tip0 = (LM.PLUG_FACE_Z_MM + LM.KEY_TIP_X_MM - start_mm) * MM - _key_tip_x(key)      # tip height at q = 0
    for i in range(n):
        t = (i + 1) * dt
        tgt, vel = ramp(t, t0, t1, 0.0, travel)
        kent.control_dofs_position_velocity([tgt], [vel], [sd])
        rec = i % k_every == 0 or i == n - 1
        if rec:
            f = drive_force(kent, sd)
        scene.step()
        if rec:
            q = _q(kent, [sd, rd])
            rows.append((t, tgt, q[0], q[1], f, float(_q(mod, [pdof])[0])))
    a = np.array(rows)
    depth = (LM.PLUG_FACE_Z_MM * MM - (tip0 - a[:, 2])) / MM        # tip below the plug face [mm]
    out = {"probe": "key_insert", "variant": v.name, "key": key, "dt": dt, "push_N": push, "speed_mm_s": speed / MM,
           "final_depth_mm": float(depth[-1]), "max_depth_mm": float(depth.max()), "seat_depth_mm": LM.KEY_SEAT_MM,
           "spin_deg_max": float(np.degrees(np.abs(a[:, 3]).max())), "plug_deg_max": float(np.degrees(np.abs(a[:, 5]).max())),
           "drive_force_N_median_inserting": float(np.median(a[(a[:, 0] > t0 + 0.5) & (depth < 20.0), 4]))
           if ((a[:, 0] > t0 + 0.5) & (depth < 20.0)).any() else float("nan"),
           "carried_weight_N": -(KEY_CARRIAGE_KG + next(iter(cb.variant(key.replace("-", "_")).entry["bodies"]
                                                            .values()))["mass"]) * 9.81,
           "finite": bool(np.isfinite(a).all())}
    if key == LM.KEY_KEY:
        out["checks"] = {"seats": abs(out["final_depth_mm"] - LM.KEY_SEAT_MM) < 0.3, "finite": out["finite"]}
    else:
        out["checks"] = {"blocked": out["max_depth_mm"] < 5.0, "finite": out["finite"]}
    out["pass"] = bool(all(out["checks"].values()))
    out["curve_header"] = "t,target_m,slide_m,spin_rad,drive_force_N,plug_rad"
    a = np.column_stack([a, depth])
    out["curve_header"] += ",depth_mm"
    out["curve"] = a
    return out


def key_turn(variant: str = "u90", dt: float = 1e-3, backend: str = "cpu", speed: float = LOCK_SPEED,
             kp: float = MOTOR_KP, kv: float = MOTOR_KV, every: float = 0.002) -> dict:
    """Key 1 seated (tip on the keyway floor, held down with <= 0.5 N) and turned by a probe motor at 60 deg/s until
    the plug is 0.5 deg short of its stop (or the deadbolt 2 deg past the jamb, ContactBench's key task), held, and
    turned back: the plug follows through the keyway contact; the drive torque, the lost motion between key and
    plug and the friction torque (half the gap between the strokes' torques) are measured."""
    from scripts.assets.contactbench.mechanisms import lock_module as LM

    gs = P.init(backend)
    v = cb.variant("lock_module", variant)
    seat = LM.KEY_SEAT_MM - 0.2
    pos, quat, _ = _key_start("key-1", seat * MM)
    tmp = _scratch()
    scene = P.make_scene(gs, dt, gravity=True)
    mod = scene.add_entity(cb.morph(v))
    kent = scene.add_entity(gs.morphs.MJCF(file=str(key_probe_xml(tmp / "key.xml", "key-1", pos, quat))))
    scene.build()
    _drop(tmp)
    cb.stiffen(kent)
    sd, rd = _dof(kent, "key_slide"), _dof(kent, "key_spin")
    kent.set_dofs_kp([400.0, kp], [sd, rd])
    kent.set_dofs_kv([3.0, kv], [sd, rd])
    kent.set_dofs_force_range([-0.5], [0.5], [sd])
    pdof, bdof = _dof(mod, v.joints["plug"]), _dof(mod, v.joints["deadbolt"])
    prm = v.params
    stop, r = prm["stop_rad"], prm["travel_per_rad_mm"] * MM
    plug_end = min(stop - np.deg2rad(0.5), prm["jamb_clear_mm"] * MM / r + np.deg2rad(2.0))
    # the key leads the plug by the keyway's lost motion: aim past plug_end by a lead, longer if the plug lags more
    lead, t0 = np.deg2rad(6.0), 0.3
    hold_z = (LM.KEY_SEAT_MM - seat) * MM + 0.0005               # 0.5 mm past the floor: pressed down by <= 0.5 N
    rows, phase, tgt, t_mark = [], "wait", 0.0, 0.0
    k_every = max(1, int(round(every / dt)))
    for i in range(int(round(30.0 / dt))):
        t = (i + 1) * dt
        q = _q(mod, [pdof, bdof])
        kq = float(_q(kent, [rd])[0])
        vel = 0.0
        if phase == "wait" and t > t0:
            phase = "turn"
        if phase == "turn":
            goal = -(plug_end + lead)
            if -q[0] >= plug_end - np.deg2rad(0.2):
                phase, t_mark, tgt = "hold", t, kq
            else:
                if tgt <= goal + 1e-12:
                    if lead > np.deg2rad(20.0):            # the key does not carry the plug: give up
                        break
                    lead += np.deg2rad(0.5)
                    goal = -(plug_end + lead)
                tgt, vel = max(tgt - speed * dt, goal), -speed
        elif phase == "hold" and t > t_mark + 0.4:
            phase = "back"
        elif phase == "back":
            tgt, vel = min(tgt + speed * dt, 0.0), speed
            if tgt >= 0.0:
                phase, t_mark, vel = "rest", t, 0.0
        elif phase == "rest" and t > t_mark + 0.4:
            break
        kent.control_dofs_position_velocity([hold_z, tgt], [0.0, vel], [sd, rd])
        rec = i % k_every == 0
        if rec:
            f = drive_force(kent, rd)
        scene.step()
        if rec:
            rows.append((t, tgt, kq, q[0], q[1], f))
    a = np.array(rows)
    tt, key_th, plug_th, x, tau = a[:, 0], -a[:, 2], -a[:, 3], a[:, 4], -a[:, 5]
    turning = np.gradient(key_th, tt)
    inner = (plug_th > np.deg2rad(10.0)) & (plug_th < plug_end - np.deg2rad(10.0))
    op = inner & (turning > 0.5 * speed)
    cl = inner & (turning < -0.5 * speed)
    # MEAN torques (the work per angle): on the return stroke the key's contact with the keyway's other wall chatters
    # at dt 0.5-1 ms (impacts every ~0.1 s that throw the friction-loaded plug ahead), so the median reads low there
    t_open = float(np.mean(tau[op])) if op.any() else float("nan")
    t_close = float(np.mean(tau[cl])) if cl.any() else float("nan")
    exp_fric = prm["friction_N"] * r
    chatter = float(np.mean(np.abs(tau[cl]) < 0.2 * exp_fric)) if cl.any() else float("nan")
    lead_op = float(np.median(key_th[op] - plug_th[op])) if op.any() else float("nan")
    lead_cl = float(np.median(key_th[cl] - plug_th[cl])) if cl.any() else float("nan")
    out = {"probe": "key_turn", "variant": v.name, "dt": dt, "speed_deg_s": float(np.degrees(speed)),
           "plug_reached_deg": float(np.degrees(plug_th.max())), "plug_target_deg": float(np.degrees(plug_end)),
           "deadbolt_max_mm": float(x.max()) / MM, "jamb_clear_mm": prm["jamb_clear_mm"],
           "key_lead_turning_deg": float(np.degrees(lead_op)), "key_lead_returning_deg": float(np.degrees(lead_cl)),
           "lost_motion_deg": float(np.degrees(lead_op - lead_cl)),
           "keyway_play_cad_deg": float(sum(v.entry["info"]["key_seat"]["play_deg"])),
           "torque_opening_Nm": t_open, "torque_closing_Nm": t_close, "friction_torque_Nm": 0.5 * (t_open - t_close),
           "expected_friction_torque_Nm": exp_fric,
           "torque_closing_median_Nm": float(np.median(tau[cl])) if cl.any() else float("nan"),
           "torque_closing_peak_Nm": float(tau[cl].min()) if cl.any() else float("nan"),
           "closing_chatter_frac": chatter,
           "final_plug_deg": float(np.degrees(plug_th[-1])), "final_deadbolt_mm": float(x[-1]) / MM,
           "finite": bool(np.isfinite(a).all())}
    out["checks"] = {"deadbolt_clears_jamb": out["deadbolt_max_mm"] >= prm["jamb_clear_mm"],
                     "friction_torque": abs(out["friction_torque_Nm"] - out["expected_friction_torque_Nm"])
                     < 0.1 * out["expected_friction_torque_Nm"],
                     "returns": abs(out["final_deadbolt_mm"]) < 1.0 + 0.5 * out["lost_motion_deg"] * r / MM * np.pi / 180,
                     "finite": out["finite"]}
    out["pass"] = bool(all(out["checks"].values()))
    out["curve_header"] = "t,key_target_rad,key_rad,plug_rad,deadbolt_m,drive_torque_Nm"
    out["curve"] = a
    return out


# ── door: ContactBench's key task (task 27) as a probe ─────────────────────────────────────────────────────────────
KEY_TURN_RATE, KEY_TURN_LEAD = np.deg2rad(35.0), np.deg2rad(18.0)      # ContactBench TURN_RATE, TURN_LEAD
KEY_CLEAR_MARGIN_MM = 0.3                                               # ContactBench CLEAR_MARGIN_MM
DOOR_KEY_OPEN_MIN_DEG = 5.0                                             # the task's success: the leaf lifts >= 5 deg


def door_key(variant: str | None = "u90", dt: float = 1e-3, backend: str = "cpu", every: float = 0.002) -> dict:
    """ContactBench's "turn key to unlock door" (task 27) and its success test, with a FREE key 1: the door with the
    doorknob parked (latch withdrawn), key 1 seated in the keyway (``info["key_seat"]``) on a probe carriage (a slide
    along the plug axis pressing it down with <= 0.5 N, a spin motor about it).  The lock probe (1.5 N.m opening
    torque: the deadbolt holds), the key turned at 35 deg/s with an 18 deg bounded lead over the plug until the
    deadbolt is 0.3 mm past the jamb (ContactBench's expert), the key withdrawn 200 mm, and the opening torque
    again (off at 15 deg): the leaf must lift >= 5 deg within 1 s.  (ContactBench welds the seated key into the plug; here it turns the plug through the
    keyway contact.)"""
    from scripts.assets.contactbench.mechanisms import lock_module as LM

    gs = P.init(backend)
    v = door_variant(variant)
    seat = LM.KEY_SEAT_MM - 0.2
    ks = v.entry["info"]["key_seat"]
    # 0.2 mm above the keyway floor (key -x = up the plug axis)
    T = np.asarray(ks["cad_pose"]) @ np.array([[1, 0, 0, -(LM.KEY_SEAT_MM - seat) * MM], [0, 1, 0, 0], [0, 0, 1, 0],
                                               [0, 0, 0, 1.0]])
    origin = np.asarray(ks["key_origin_cad"], float)
    pos = T[:3, :3] @ origin + T[:3, 3]
    from scripts.assets.contactbench.mjcf import quat_from_matrix

    tmp = _scratch()
    xml = key_probe_xml(tmp / "key.xml", "key-1", pos, quat_from_matrix(T[:3, :3]), slide_range=(-0.21, 0.01))
    scene, ent, (kent,) = _door_scene(gs, v, dt, extra=[gs.morphs.MJCF(file=str(xml))])
    _drop(tmp)
    cb.stiffen(kent)
    park(ent, v, "doorknob")
    J = v.joints
    hd, pd, bd = (_dof(ent, J[r]) for r in ("hinge", "plug", "deadbolt"))
    sd, rd = _dof(kent, "key_slide"), _dof(kent, "key_spin")
    kent.set_dofs_kp([400.0, MOTOR_KP], [sd, rd])
    kent.set_dofs_kv([3.0, MOTOR_KV], [sd, rd])
    kent.set_dofs_force_range([-0.5], [0.5], [sd])
    prm = v.params["lock_module"]
    r, stop = prm["travel_per_rad_mm"] * MM, prm["stop_rad"]
    x_goal = (prm["jamb_clear_mm"] + KEY_CLEAR_MARGIN_MM) * MM
    hold_z = (LM.KEY_SEAT_MM - seat) * MM + 0.0005
    out_z, out_speed = -0.200, 0.080          # withdrawn 200 mm (clear of the lifting leaf) at 80 mm/s
    t_lock = (0.3, 0.8)
    rows, phase, tgt, z_tgt = [], "settle", 0.0, hold_z
    marks = {}
    k_every = max(1, int(round(every / dt)))
    t_max = 2.0 + 3.0 * stop / KEY_TURN_RATE + 2.0 + 6.0
    wall0 = time.time()
    for i in range(int(round(t_max / dt))):
        t = (i + 1) * dt
        qp, qb = (float(x) for x in _q(ent, [pd, bd]))
        tau, vel, z_vel = 0.0, 0.0, 0.0
        if phase == "settle" and t >= t_lock[0]:
            phase = "lock_probe"
        if phase == "lock_probe":
            tau = -DOOR_PROBE_NM
            if t >= t_lock[1]:
                phase, marks["turn"] = "turn_wait", t
        if phase == "turn_wait" and t >= marks["turn"] + 0.3:     # the leaf back on its stop
            phase = "turn"
        if phase == "turn":
            if qb >= x_goal:
                phase, marks["turned"] = "hold", t
                tgt = float(_q(kent, [rd])[0])
            else:
                nxt = tgt - KEY_TURN_RATE * dt
                if nxt < qp - KEY_TURN_LEAD:                           # bounded lead over the measured plug
                    nxt = max(tgt, qp - KEY_TURN_LEAD)
                else:
                    vel = -KEY_TURN_RATE
                tgt = nxt
                if t > marks["turn"] + 0.3 + 3.0 * stop / KEY_TURN_RATE + 2.0:
                    break                                              # the key does not carry the plug
        elif phase == "hold" and t >= marks["turned"] + 0.3:
            phase, marks["withdraw"] = "withdraw", t
            kent.set_dofs_force_range([-2.0], [2.0], [sd])
        elif phase == "withdraw":
            z_tgt, z_vel = max(z_tgt - out_speed * dt, out_z), -out_speed
            if z_tgt <= out_z:
                phase, marks["open"] = "open", t + 0.2
                z_vel = 0.0
        elif phase == "open":
            if t >= marks["open"] and not marks.get("open_off"):
                if np.degrees(-float(_q(ent, [hd])[0])) >= DOOR_OPEN_STOP_DEG:
                    marks["open_off"] = t                                  # as the door probe: off at 15 deg
                else:
                    tau = -DOOR_PROBE_NM
            if t >= marks["open"] + 1.0:
                break
        ent.control_dofs_force([tau], [hd])
        kent.control_dofs_position_velocity([z_tgt, tgt], [z_vel, vel], [sd, rd])
        rec = i % k_every == 0
        if rec:
            f = drive_force(kent, rd)
        scene.step()
        if rec:
            qh = float(_q(ent, [hd])[0])
            kq = _q(kent, [sd, rd])
            rows.append((t, np.degrees(-qh), qp, qb, tgt, kq[1], kq[0], f, tau))
    wall = time.time() - wall0
    a = np.array(rows)
    t = a[:, 0]
    lock_win = (t >= t_lock[0]) & (t < t_lock[1] + 0.1)
    turned = "turned" in marks
    turning = turned & (t > marks["turn"] + 0.6) & (t < marks.get("turned", 0.0)) if turned else np.zeros(len(t), bool)
    inner = turning & (-a[:, 2] > np.deg2rad(10.0)) & (-a[:, 2] < stop - np.deg2rad(10.0))
    opened = (t >= marks["open"]) if "open" in marks else np.zeros(len(t), bool)
    out = {"probe": "door_key", "variant": v.name, "dt": dt, "ms_per_step": round(1e3 * wall / max(1, i), 3),
           "probe_torque_Nm": DOOR_PROBE_NM, "locked_deg": float(np.abs(a[lock_win, 1]).max()),
           "free_play_deadbolt_deg": free_play_deg(v)["deadbolt"],
           "turned": turned, "plug_turned_deg": float(np.degrees(-a[:, 2].min())),
           "deadbolt_at_release_mm": float(a[t <= marks.get("withdraw", t[-1]), 3].max()) / MM,
           "deadbolt_goal_mm": x_goal / MM, "jamb_clear_mm": prm["jamb_clear_mm"],
           "deadbolt_after_withdraw_mm": float(a[opened, 3][0]) / MM if opened.any() else float("nan"),
           "turn_torque_Nm": float(np.mean(-a[inner, 7])) if inner.any() else float("nan"),
           "friction_torque_Nm": prm["friction_N"] * r,
           "turn_s": round(marks["turned"] - marks["turn"] - 0.3, 3) if turned else float("nan"),
           "opened_deg": float(a[opened, 1].max()) if opened.any() else float("nan"),
           "finite": bool(np.isfinite(a).all())}
    out["checks"] = {"locked": out["locked_deg"] < DOOR_LOCK_LIMIT_DEG, "turned": turned,
                     "deadbolt_stays_clear": out["deadbolt_after_withdraw_mm"] >= prm["jamb_clear_mm"],
                     "opens": out["opened_deg"] >= DOOR_KEY_OPEN_MIN_DEG, "finite": out["finite"]}
    out["pass"] = bool(all(out["checks"].values()))
    out["curve_header"] = "t,leaf_deg,plug_rad,deadbolt_m,key_target_rad,key_rad,key_slide_m,key_torque_Nm,hinge_Nm"
    out["curve"] = a
    return out


# ── load + settle of every door variant ────────────────────────────────────────────────────────────────────────────
def settle(variant: str | None = None, dt: float = 1e-3, backend: str = "cpu", t_end: float = 1.0) -> dict:
    """check.py's mechanism test for one door variant (the frame on a plane, the knob preload applied, gravity):
    after ``t_end`` every joint finite and at rest within 0.5 deg / 0.5 mm, no contact inside the door."""
    gs = P.init(backend)
    v = door_variant(variant)
    scene = P.make_scene(gs, dt, gravity=True)
    scene.add_entity(gs.morphs.Plane())
    ent = scene.add_entity(cb.morph(v))
    t_build = time.time()
    scene.build()
    t_build = time.time() - t_build
    cb.stiffen(ent)
    cb.apply_dof_forces(ent, v)
    names = list(v.joints)
    dofs = [_dof(ent, v.joints[r]) for r in names]
    vmax = 0.0
    for i in range(int(round(t_end / dt))):
        scene.step()
        if i % 50 == 0:
            vmax = max(vmax, float(np.abs(ent.get_dofs_velocity(dofs).cpu().numpy()).max()))
    q = _q(ent, dofs)
    c = ent.get_contacts(with_entity=ent)
    n_self = int(len(c["geom_a"])) if isinstance(c, dict) else -1
    dev = {r: float(x) for r, x in zip(names, q, strict=True)}
    ok = all(abs(x) < (5e-4 if r in ("latch", "deadbolt") else np.deg2rad(0.5)) for r, x in dev.items())
    out = {"probe": "settle", "variant": v.name, "dt": dt, "joints": dev, "vel_max": vmax, "self_contacts": n_self,
           "build_s": round(t_build, 1), "finite": bool(np.isfinite(q).all())}
    out["pass"] = bool(ok and out["finite"])
    out["curve_header"] = "joint,q"
    out["curve"] = np.array([[i, x] for i, x in enumerate(q)])
    return out


PROBES = {"lock_plug": lock_plug, "door": door, "door_law": door_law, "door_unlatch": door_unlatch,
          "key_insert": key_insert, "key_turn": key_turn, "door_key": door_key, "settle": settle}
DEFAULT_VARIANT = {"lock_plug": "u90", "key_insert": "u90", "key_turn": "u90", "door_key": "u90"}


def save(r: dict, out: Path | None = None) -> Path:
    curve = r.pop("curve")
    header = r.pop("curve_header")
    if out is None:
        tag = "".join(f"_{r[k]}" for k in ("key", "bolt") if k in r)
        out = OUT / f"{r['probe']}_{r['variant'] or 'default'}{tag}_dt{r['dt'] * 1e3:g}ms.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out, curve, delimiter=",", header=header, comments="")
    out.with_suffix(".json").write_text(json.dumps(r, indent=1, default=float))
    return out


# ── summary of the saved runs: every validation number against its reference ───────────────────────────────────────
def _rows_of(r: dict) -> list[tuple]:
    """(quantity, value, reference, unit, kind, source) of one saved probe result; kind "rel" (deviation in % of
    the reference), "abs" (value - reference), "max" / "min" (value must stay below / above the reference)."""
    p = r["probe"]
    R = []
    if p == "lock_plug":
        R += [("gear ratio", r["deadbolt_mm_per_rad"], r["travel_per_rad_mm"], "mm/rad", "rel", "CAD pinion (CB)"),
              ("stop", r["stop_deg"], r["stop_cad_deg"], "deg", "rel", "CAD travel 25.01 mm / r (CB)"),
              ("jamb clear angle", r["deadbolt_clears_jamb_at_deg"], r["jamb_clear_cad_deg"], "deg", "rel",
               "24.49 mm / r (CB)"),
              ("friction torque", r["friction_torque_Nm"], r["expected_friction_torque_Nm"], "N.m", "rel",
               "1.25 N x r (CB estimate)"),
              ("gear slip (max)", r["gear_slip_max_mm"], 0.0, "mm", "abs", "rigid rack and pinion"),
              ("returns: deadbolt", r["final_deadbolt_mm"], 0.3, "mm", "max", "CB check")]
    elif p == "door":
        R += [("locked, both bolts", r["locked_both_bolts_deg"], r["free_play_latch_deg"], "deg", "abs",
               "CAD latch roof gap / arm (CB limit 0.6)"),
              ("locked, deadbolt alone", r["locked_deadbolt_only_deg"], r["free_play_deadbolt_deg"], "deg", "abs",
               "CAD deadbolt roof gap / arm (CB limit 0.6)"),
              ("opens unlocked", r["opened_unlocked_deg"], DOOR_OPEN_MIN_DEG, "deg", "min",
               "CB check (torque off at 15 deg)"),
              ("falls shut", r["shut_after_release_deg"], 1.0, "deg", "max", "CB check"),
              ("relocked", r["relocked_deg"], r["free_play_latch_deg"], "deg", "abs", "CAD latch free play")]
    elif p == "door_law":
        hold = r["hold_torque_Nm_at"]
        model = r["model_torque_Nm_at"]
        for k in sorted(hold, key=float):
            R.append((f"weight moment at {k} deg", hold[k], model[k], "N.m", "rel", "print masses, CAD COM (CB)"))
        R.append(("hinge damping", r["hinge_damping_fit"], r["hinge_damping"], "N.m.s/rad", "rel", "CB HINGE_KD"))
    elif p == "door_unlatch":
        R += [(f"{r['bolt']} holds 1.5 N.m", r["held_deg"], r["free_play_deg"], "deg", "abs", "CAD free play"),
              (f"{r['bolt']} frees at spindle", r["spindle_deg_at_free"], r["jamb_clear_deg"], "deg", "rel",
               "jamb clear / r (CB)"),
              (f"{r['bolt']} frees at bolt travel", r["bolt_retracted_mm_at_free"], r["jamb_clear_mm"], "mm", "rel",
               "CAD engagement (CB)"),
              (f"{r['bolt']} gear slip at release", r["gear_slip_mm_at_free"], 0.0, "mm", "abs", "rigid gear")]
    elif p == "key_insert":
        if r["key"] == "key-1":
            R.append(("key-1 seats", r["final_depth_mm"], r["seat_depth_mm"], "mm", "abs", "CAD keyway depth"))
            R.append(("key-1 insertion force", r["drive_force_N_median_inserting"], r["carried_weight_N"], "N",
                      "abs", "carriage + key weight (no keyway drag)"))
        else:
            R.append((f"{r['key']} blocked at the face", r["max_depth_mm"], 0.0, "mm", "abs",
                      "CAD: blade wider than the keyway"))
    elif p == "key_turn":
        R += [("key turn friction torque", r["friction_torque_Nm"], r["expected_friction_torque_Nm"], "N.m", "rel",
               "1.25 N x r (CB estimate)"),
              ("key turn: deadbolt max", r["deadbolt_max_mm"], r["jamb_clear_mm"], "mm", "min", "jamb clear (CB)"),
              ("key lost motion", r["lost_motion_deg"], r["keyway_play_cad_deg"], "deg", "rel",
               "CAD: blade's free turn in the keyway"),
              ("key return: chatter fraction", r["closing_chatter_frac"], 0.0, "-", "abs", "smooth contact")]
    elif p == "door_key":
        R += [("key task: locked", r["locked_deg"], r["free_play_deadbolt_deg"], "deg", "abs", "CAD free play"),
              ("key task: deadbolt turned to", r["deadbolt_at_release_mm"], r["deadbolt_goal_mm"], "mm", "min",
               "CB expert: jamb + 0.3 mm"),
              ("key task: deadbolt after withdrawal", r["deadbolt_after_withdraw_mm"], r["jamb_clear_mm"], "mm",
               "min", "jamb clear (friction spring holds it)"),
              ("key task: turn torque", r["turn_torque_Nm"], r["friction_torque_Nm"], "N.m", "rel",
               "1.25 N x r (CB estimate)"),
              ("key task: opens", r["opened_deg"], DOOR_KEY_OPEN_MIN_DEG, "deg", "min", "CB task success")]
    elif p == "settle":
        R.append(("settle: worst joint", max(abs(x) for x in r["joints"].values()), 0.0, "rad|m", "abs",
                  "check.py: 0.5 deg / 0.5 mm"))
        R.append(("settle: peak joint speed", r["vel_max"], 1.0, "rad/s|m/s", "max", "nothing flung"))
    return R


def summary(out_dir: Path = OUT) -> list[dict]:
    """Every saved result in ``out_dir`` as rows {probe, variant, tag, dt_ms, quantity, value, reference, unit,
    deviation, deviation_pct, source, pass}; written to ``summary.csv`` / ``summary.json`` there."""
    rows = []
    for f in sorted(out_dir.glob("*.json")):
        if f.name.startswith("summary"):
            continue
        r = json.loads(f.read_text())
        if "probe" not in r:
            continue
        tag = r.get("key") or r.get("bolt") or ""
        for q, val, ref, unit, kind, src in _rows_of(r):
            dev = val - ref
            pct = 100.0 * dev / ref if kind == "rel" and ref else float("nan")
            rows.append({"probe": r["probe"], "variant": r["variant"], "tag": tag, "dt_ms": r["dt"] * 1e3,
                         "quantity": q, "value": val, "reference": ref, "unit": unit, "deviation": dev,
                         "deviation_pct": pct, "source": src, "pass": r.get("pass")})
    import csv

    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["probe"])
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{x:.6g}" if isinstance(x, float) else x) for k, x in row.items()})
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=1, default=float))
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "summary":
        rows = summary(Path(argv[1]) if len(argv) > 1 else OUT)
        bad = sorted({(r["probe"], r["variant"], r["tag"], r["dt_ms"]) for r in rows if r["pass"] is False})
        print(f"{len(rows)} rows -> {OUT / 'summary.csv'}; failed runs: {bad or 'none'}")
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", choices=sorted(PROBES))
    ap.add_argument("--variant", default=None)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--key", default="key-1", help="key_insert: key-1 | key-2 | key-3")
    ap.add_argument("--bolt", default="latch", help="door_unlatch: latch | deadbolt")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--shard", default="0/1", help="settle --variant all: run every n-th variant from i (i/n)")
    a = ap.parse_args(argv)
    variant = a.variant if a.variant is not None else DEFAULT_VARIANT.get(a.probe, "")
    if a.probe == "settle" and (variant == "all" or "," in variant):
        names = door_variants() if variant == "all" else [x for x in variant.split(",") if x]
        i, n = (int(x) for x in a.shard.split("/"))
        bad = []
        for name in names[i::n]:
            r = settle(name, a.dt, a.backend)
            path = save(r)
            print(f"{r['variant']}: pass {r['pass']} vel_max {r['vel_max']:.3g} joints "
                  + " ".join(f"{k} {x:.3g}" for k, x in r["joints"].items()) + f" -> {path.name}", flush=True)
            if not r["pass"]:
                bad.append(r["variant"])
        print(f"settle: {len(names[i::n]) - len(bad)} / {len(names[i::n])} pass" + (f"; fail {bad}" if bad else ""))
        return
    kw = {}
    if a.probe == "key_insert":
        kw["key"] = a.key
    if a.probe == "door_unlatch":
        kw["bolt"] = a.bolt
    r = PROBES[a.probe](variant, a.dt, a.backend, **kw)
    path = save(r, a.out)
    print(json.dumps({k: v for k, v in r.items()}, indent=1, default=float))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
