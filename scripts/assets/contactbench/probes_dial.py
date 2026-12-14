"""Probes of the ContactBench dials in Genesis 0.4.3: ContactBench's ``force-bench kit check`` protocol for the
three dials (``force_bench.kit.mechanisms.dial``: ``_probe_hub``, ``_probe_push``), driven through the knob's own
joints (a torque ramp, then a compliant position drive; no robot), plus contact-free probes of the mechanism laws.

    python -m scripts.assets.contactbench.probes_dial hub  --asset dial --variant flat --dt 1e-3
    python -m scripts.assets.contactbench.probes_dial hub  --asset dial_snap_to_position --variant round --dt 2e-3
    python -m scripts.assets.contactbench.probes_dial push --variant flat --dt 1e-3
    python -m scripts.assets.contactbench.probes_dial law  --asset dial_push_down_to_turn --variant flat
    python -m scripts.assets.contactbench.probes_dial summary          # table of every JSON in --out vs reference

Each run writes ``<out>/<probe>_<asset>_<variant>_dt<dt>.csv`` (the trace) and ``.json`` (the numbers, the
ContactBench reference and the deviation).  Default ``--out``: outputs/contactbench/probes/dial (under the repo).

Protocol (ContactBench's constants): sweep drive ke 20 N.m/rad, kd 0.3 N.m.s/rad; breakaway torque ramp 2.5 N.m/s
until 1 deg of slip; sweep 90 deg (standard) / 150 deg (snap) at 45 deg/s; release 0.8 s.  Snap: park the knob
20 deg off the 0 deg detent and let go.  Push: compliant drive (4, 0.05) toward 15 deg unpressed; a press force ramp
15 N/s to 40 N with 20 N.s/m on the slide; turn to 90 deg pressed; let go; turn back to 0 unpressed; rest.
Gravity is on (ContactBench's rig); CPU backend.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dexsuite.utils import contactbench as cb  # noqa: E402
from scripts.assets.contactbench.probes import init, make_scene  # noqa: E402

OUT = REPO / "outputs" / "contactbench" / "probes" / "dial"
MM = 1e-3
KE_ANG, KD_ANG = 20.0, 0.3          # the sweep drive (1 N.m of resistance lags it 2.9 deg)
KD_LIN = 20.0                       # N.s/m on the knob slide while the probe presses it
PRESS_F_MAX, PRESS_F_RATE = 40.0, 15.0
SWEEP_RATE = np.radians(45.0)
TAU_RAMP, TAU_MAX = 2.5, 4.0
BREAK_DEG = 1.0
BEARING_KD = 2.0e-4

#: ContactBench's MEASURED probe numbers (dial.py docstring, ``force-bench kit check``, flat / round knob)
REFERENCE = {
    "dial": {
        "breakaway_torque_Nm": {"flat": 1.04, "round": 1.04},
        "turning_torque_median_Nm": {"flat": 0.72, "round": 0.95},
        "coulomb_estimate_Nm": 0.96,
        "pad_deflection_mm_at_rest": [0.68, 0.70],
        "pad_deflection_mm_sweep": [0.65, 0.71],
        "drift_after_release_deg": 0.0,
        "stick_slip_range_Nm": [0.2, 1.0],
    },
    "dial_snap_to_position": {
        "detents_deg": {"flat": [0.0, 59.4, 119.3], "round": [59.2, 119.2]},
        "detent_spacing_deg": {"flat": 59.7, "round": 60.0},
        "detent_peaks_deg": [31.7, 89.7, 145.6],
        "pad_deflection_mm_seated": 0.24, "pad_deflection_mm_peak": 1.11,
        "peak_turning_torque_Nm": {"flat": 1.65, "round": 1.66},
        "breakaway_torque_Nm": 0.58,
        "released_20deg_off_detent_ends_at_deg": 21.5,
    },
    "dial_push_down_to_turn": {
        "unpressed_rotation_deg": {"flat": 0.95, "round": 0.93},
        "unpressed_torque_Nm": 1.0,
        "press_force_N": {"0.50mm": [3.1, 3.8], "1.00mm": [7.1, 7.8], "2.00mm": [13.8, 15.6], "3.00mm": 23.3,
                          "3.45mm": {"flat": 27.0, "round": 26.8}},
        "pressed_turn_deg": 89.3,
        "pressed_turning_torque_Nm": {"flat": 0.19, "round": 0.19},
        "coulomb_pressed_turn_Nm": 0.28,
        "released_at_90_press_mm": 3.0,
        "returned_to_0_press_mm": 0.05,
    },
}


# ── scene and drive ───────────────────────────────────────────────────────────────────────────────────────────────
def load(asset: str, variant: str, dt: float, backend: str = "cpu", gravity: bool = True, xml: str | None = None):
    """The variant on a scene; ``xml`` swaps in another MJCF file of the same variant (experiments)."""
    import dataclasses

    gs = init(backend)
    v = cb.variant(asset, variant)
    if xml:
        v = dataclasses.replace(v, entry={**v.entry, "files": {"module": str(Path(xml).resolve())}})
    scene = make_scene(gs, dt, gravity=gravity)
    ent = scene.add_entity(cb.morph(v))
    scene.build()
    cb.stiffen(ent)
    cb.apply_dof_forces(ent, v)
    return gs, v, scene, ent


class Drive:
    """ContactBench's probe driver on Genesis dofs: per dof either a PD drive (kp, kv, target) or a force; ``damp``
    adds joint damping (implicit) to a force-driven dof, as ContactBench's drive kd on a force-ramped slide."""

    def __init__(self, ent, dofs: dict[str, int]):
        self.ent, self.d = ent, dofs
        self.mode = {k: ("force", 0.0, 0.0, 0.0) for k in dofs}
        self.base_damp = {k: float(ent.get_dofs_damping([i]).cpu().numpy().reshape(-1)[0]) for k, i in dofs.items()}
        self.extra = {k: 0.0 for k in dofs}

    def pd(self, key, kp, kv, target):
        i = self.d[key]
        if self.mode[key][:3] != ("pd", kp, kv):
            self.ent.set_dofs_kp([kp], [i])
            self.ent.set_dofs_kv([kv], [i])
        self._damp(key, 0.0)
        self.mode[key] = ("pd", kp, kv, target)
        self.ent.control_dofs_position([target], [i])

    def force(self, key, f, damp=0.0):
        self._damp(key, damp)
        self.mode[key] = ("force", 0.0, 0.0, f)
        self.ent.control_dofs_force([f], [self.d[key]])

    def _damp(self, key, extra):
        if extra != self.extra[key]:
            self.ent.set_dofs_damping([self.base_damp[key] + extra], [self.d[key]])
            self.extra[key] = extra

    def state(self, key):
        i = self.d[key]
        return (float(self.ent.get_dofs_position([i]).cpu().numpy().reshape(-1)[0]),
                float(self.ent.get_dofs_velocity([i]).cpu().numpy().reshape(-1)[0]))

    def effort(self, key):
        """The drive's generalised force on the dof (ContactBench: ke (qt - q) - kd w + f)."""
        q, w = self.state(key)
        m, kp, kv, x = self.mode[key]
        if m == "pd":
            return kp * (x - q) - kv * w
        return x - self.extra[key] * w


def _run(scene, plan, dt, record):
    """plan: [(name, duration, fn(t))]; record(name, t) after every step.  Returns the wall time per step."""
    t0, n = time.time(), 0
    for name, dur, fn in plan:
        for i in range(int(round(dur / dt))):
            fn(i * dt)
            scene.step()
            record(name, (i + 1) * dt)
            n += 1
    return 1e3 * (time.time() - t0) / max(n, 1)


def _cluster(xs, tol=8.0):
    out = []
    for x in sorted(xs):
        if out and x - out[-1][-1] < tol:
            out[-1].append(x)
        else:
            out.append([x])
    return [float(np.mean(c)) for c in out]


def _dev(got, ref):
    if got is None or ref is None:
        return None
    return round(float(got) / float(ref) - 1.0, 4) if abs(float(ref)) > 1e-9 else round(float(got) - float(ref), 4)


# ── standard / snap: hub probe ────────────────────────────────────────────────────────────────────────────────────
def hub(asset: str = "dial", variant: str = "flat", dt: float = 1e-3, backend: str = "cpu",
        knob_armature: float | None = None, xml: str | None = None) -> dict:
    gs, v, scene, ent = load(asset, variant, dt, backend, xml=xml)
    kind = v.entry["info"]["type"]
    q0 = v.entry["info"]["pad_preload_mm"]
    kdof = ent.get_joint(v.joints["knob"]).dofs_idx_local[0]
    if knob_armature is not None:
        ent.set_dofs_armature([knob_armature], [kdof])
    pdofs = [ent.get_joint(v.joints[f"pad_{k}"]).dofs_idx_local[0] for k in range(6)]
    drv = Drive(ent, {"ang": kdof})
    solver = ent._solver
    sweep = np.radians(90.0 if kind == "standard" else 150.0)
    st = {"a0": None, "broke": None, "tau_break": float("nan"), "a_start": None, "park0": None}

    def settle(t):
        drv.force("ang", 0.0)

    def ramp(t):
        a, _ = drv.state("ang")
        if st["a0"] is None:
            st["a0"] = a
        if st["broke"] is None and abs(a - st["a0"]) > np.radians(BREAK_DEG):
            st["broke"], st["tau_break"] = a, min(TAU_MAX, TAU_RAMP * t)
        if st["broke"] is not None:
            drv.pd("ang", KE_ANG, KD_ANG, st["broke"])
        else:
            drv.force("ang", min(TAU_MAX, TAU_RAMP * (t + dt)))

    def sweep_fn(t):
        if st["a_start"] is None:
            st["a_start"] = drv.state("ang")[0]
        drv.pd("ang", KE_ANG, KD_ANG, st["a_start"] + min(sweep, SWEEP_RATE * (t + dt)))

    def release(t):
        drv.force("ang", 0.0)

    def park(t):
        if st["park0"] is None:
            st["park0"] = drv.state("ang")[0]
        goal = np.radians(20.0)
        drv.pd("ang", KE_ANG, KD_ANG, st["park0"] + np.clip(goal - st["park0"], -SWEEP_RATE * (t + dt),
                                                               SWEEP_RATE * (t + dt)))

    plan = [("settle", 0.3, settle), ("breakaway", TAU_MAX / TAU_RAMP + 0.5, ramp),
            ("sweep", sweep / SWEEP_RATE + 0.3, sweep_fn), ("release", 0.8, release)]
    if kind == "snap":
        plan += [("park", np.radians(150.0) / SWEEP_RATE + 0.6, park), ("let_go", 1.0, release)]
    names = [p[0] for p in plan]
    rows = []

    def record(name, t):
        a, w = drv.state("ang")
        qp = ent.get_dofs_position(pdofs).cpu().numpy().reshape(-1)
        fc = solver.dofs_state.qf_constraint.to_numpy()[:, 0][pdofs]      # the hub's push on each pad, outward
        rows.append([names.index(name), t, a, w, drv.effort("ang"), *(qp / MM + q0), *fc])

    ms = _run(scene, plan, dt, record)
    R = np.asarray(rows, float)
    sw = R[R[:, 0] == names.index("sweep")]
    ang, tau, pads = sw[:, 2], sw[:, 4], sw[:, 5:11]
    a0 = ang[0]
    moving = ((ang - a0) > np.radians(5.0)) & ((ang - a0) < sweep - np.radians(2.0))
    rel = R[R[:, 0] == names.index("release")]
    rest = R[R[:, 0] == names.index("settle")][-1]
    w = max(1, int(round(0.02 / dt)))
    tau_s = np.convolve(tau, np.ones(w) / w, mode="same")
    res = {"asset": v.asset, "variant": v.name, "type": kind, "dt": dt,
           "knob_armature": float(ent.get_dofs_armature([kdof]).cpu().numpy().reshape(-1)[0]),
           "breakaway_torque_Nm": round(float(st["tau_break"]), 4),
           "sweep_deg": round(float(np.degrees(ang[-1] - a0)), 2),
           "turning_torque_mean_Nm": round(float(tau[moving].mean()), 4),
           "turning_torque_min_max_Nm": [round(float(tau[moving].min()), 4), round(float(tau[moving].max()), 4)],
           "turning_torque_p5_p95_Nm": np.round(np.percentile(tau[moving], [5, 95]), 4).tolist(),
           "turning_torque_20ms_min_max_Nm": [round(float(tau_s[moving].min()), 4),
                                              round(float(tau_s[moving].max()), 4)],
           "drift_after_release_deg": round(float(np.degrees(abs(rel[-1, 2] - rel[0, 2]))), 3),
           "pad_deflection_mm_at_rest": np.round(rest[5:11], 4).tolist(),
           "pad_contact_force_N_at_rest": np.round(rest[11:17], 3).tolist(),
           "pad_deflection_mm_sweep_min_max": [round(float(pads.min()), 4), round(float(pads.max()), 4)],
           "finite": bool(np.isfinite(R).all()), "ms_per_step": round(ms, 3)}
    ref = REFERENCE[v.asset]
    knob = "flat" if v.name.startswith("flat") else "round"
    if kind == "standard":
        tm = tau[moving]
        res["turning_torque_median_Nm"] = round(float(np.median(tm)), 4)
        res["turning_torque_ripple"] = round(float((np.percentile(tm, 95) - np.percentile(tm, 5))
                                                   / max(abs(np.median(tm)), 1e-6)), 3)
        res["coulomb_Nm"] = v.entry["info"]["coulomb_brake_Nm"]
        res["deviation"] = {"breakaway": _dev(res["breakaway_torque_Nm"], ref["breakaway_torque_Nm"][knob]),
                            "turning_median": _dev(res["turning_torque_median_Nm"],
                                                   ref["turning_torque_median_Nm"][knob]),
                            "turning_median_vs_coulomb": _dev(res["turning_torque_median_Nm"], res["coulomb_Nm"]),
                            "pad_force_vs_k_q0": _dev(float(np.mean(res["pad_contact_force_N_at_rest"])),
                                                      v.entry["info"]["pad_preload_force_N"])}
        res["pass"] = bool(res["finite"] and 0.05 < res["breakaway_torque_Nm"] < 3.0 and res["sweep_deg"] > 85.0
                           and res["drift_after_release_deg"] < 1.0)
    else:
        pm = pads.mean(axis=1)
        adeg = np.degrees(ang - a0)
        lo, hi = pm.min(), pm.max()
        mins = [float(adeg[i]) for i in range(1, len(pm) - 1)
                if pm[i] <= pm[i - 1] and pm[i] <= pm[i + 1] and pm[i] < lo + 0.15 * (hi - lo)]
        maxs = [float(adeg[i]) for i in range(1, len(pm) - 1)
                if pm[i] >= pm[i - 1] and pm[i] >= pm[i + 1] and pm[i] > hi - 0.15 * (hi - lo)]
        res["detents_deg"] = [round(m, 1) for m in _cluster(mins)]
        res["detent_peaks_deg"] = [round(m, 1) for m in _cluster(maxs)]
        sp = np.diff(res["detents_deg"])
        res["detent_spacing_deg"] = round(float(np.mean(sp)), 2) if len(sp) else None
        res["peak_turning_torque_Nm"] = round(float(np.abs(tau[moving]).max()), 4)
        res["peak_turning_torque_20ms_Nm"] = round(float(tau_s[moving].max()), 4)
        res["analytic_torque_Nm"] = v.entry["info"]["analytic_torque_Nm"]
        res["pad_deflection_mm_seated_peak"] = [round(float(lo), 4), round(float(hi), 4)]
        lg = R[R[:, 0] == names.index("let_go")]
        res["released_20deg_off_detent_ends_at_deg"] = round(float(np.degrees(lg[-1, 2])), 2)
        res["deviation"] = {
            "breakaway": _dev(res["breakaway_torque_Nm"], ref["breakaway_torque_Nm"]),
            "peak_torque": _dev(res["peak_turning_torque_Nm"], ref["peak_turning_torque_Nm"][knob]),
            "peak_torque_20ms": _dev(res["peak_turning_torque_20ms_Nm"], ref["peak_turning_torque_Nm"][knob]),
            "detent_spacing": _dev(res["detent_spacing_deg"], ref["detent_spacing_deg"][knob]),
            "pad_seated": _dev(lo, ref["pad_deflection_mm_seated"]),
            "pad_peak": _dev(hi, ref["pad_deflection_mm_peak"]),
            "released_end_deg": round(res["released_20deg_off_detent_ends_at_deg"]
                                      - ref["released_20deg_off_detent_ends_at_deg"], 2)}
        res["pass"] = bool(res["finite"] and res["breakaway_torque_Nm"] > 0.02 and res["detent_spacing_deg"]
                           is not None and abs(res["detent_spacing_deg"] - 60.0) < 4.0 and res["sweep_deg"] > 140.0)
    res["reference"] = {k: (x[knob] if isinstance(x, dict) and knob in x else x) for k, x in ref.items()}
    header = "phase,t,angle_rad,omega,tau_Nm," + ",".join(f"pad{k}_mm" for k in range(6)) + "," + \
             ",".join(f"pad{k}_hub_N" for k in range(6))
    return {**res, "phases": names, "curve": R, "header": header}


# ── push-down: gate, press, pressed turn, stays down, pops up ────────────────────────────────────────────────────
def push(variant: str = "flat", dt: float = 1e-3, backend: str = "cpu", knob_armature: float | None = None,
         xml: str | None = None) -> dict:
    asset = "dial_push_down_to_turn"
    gs, v, scene, ent = load(asset, variant, dt, backend, xml=xml)
    info = v.entry["info"]
    kdof = ent.get_joint(v.joints["knob"]).dofs_idx_local[0]
    ldof = ent.get_joint(v.joints["press"]).dofs_idx_local[0]
    pl = [ent.get_joint(v.joints[p]).dofs_idx_local[0] for p in ("plate_mx", "plate_px")]
    if knob_armature is not None:
        ent.set_dofs_armature([knob_armature], [kdof])
    drv = Drive(ent, {"ang": kdof, "lin": ldof})
    try_ang, turn = np.radians(15.0), np.radians(90.0)

    def settle(t):
        drv.force("ang", 0.0)
        drv.force("lin", 0.0)

    def try_turn(t):
        drv.pd("ang", 4.0, 0.05, min(try_ang, try_ang * (t + dt) / 0.5))
        drv.force("lin", 0.0)

    def back(t):
        drv.pd("ang", 4.0, 0.05, 0.0)
        drv.force("lin", 0.0)

    def press(t):
        drv.pd("ang", 4.0, 0.05, 0.0)
        drv.force("lin", -min(PRESS_F_MAX, PRESS_F_RATE * (t + dt)), damp=KD_LIN)

    def turn_fn(t):
        drv.pd("ang", KE_ANG, KD_ANG, min(turn, SWEEP_RATE * (t + dt)))
        drv.force("lin", -PRESS_F_MAX, damp=KD_LIN)

    def let_go(t):
        drv.force("ang", 0.0)
        drv.force("lin", 0.0)

    def return_fn(t):
        drv.pd("ang", KE_ANG, KD_ANG, max(0.0, turn - SWEEP_RATE * (t + dt)))
        drv.force("lin", 0.0)

    plan = [("settle", 0.3, settle), ("try", 1.0, try_turn), ("back", 0.4, back),
            ("press", PRESS_F_MAX / PRESS_F_RATE + 0.4, press), ("turn", turn / SWEEP_RATE + 0.3, turn_fn),
            ("let_go", 1.0, let_go), ("return", turn / SWEEP_RATE + 0.6, return_fn), ("rest", 0.5, settle)]
    names = [p[0] for p in plan]
    rows = []

    def record(name, t):
        a, w = drv.state("ang")
        z, vz = drv.state("lin")
        qp = ent.get_dofs_position(pl).cpu().numpy().reshape(-1)
        rows.append([names.index(name), t, a, w, drv.effort("ang"), z, vz, -drv.effort("lin"), *(qp / MM)])

    ms = _run(scene, plan, dt, record)
    R = np.asarray(rows, float)
    ph = lambda n: R[R[:, 0] == names.index(n)]     # noqa: E731
    tr = ph("try")
    pr = ph("press")
    z, fz = pr[:, 5], pr[:, 7]

    def force_at(d):
        i = np.flatnonzero(-z >= d)
        return round(float(fz[i[0]]), 3) if len(i) else None

    stroke, engage = info["press_stroke_mm"] * MM, info["gate_engagement_mm"] * MM
    depths = {"0.50mm": 0.5 * MM, "1.00mm": 1.0 * MM, "2.00mm": 2.0 * MM, "3.00mm": engage,
              "3.45mm": stroke - 0.05 * MM}
    curve = {k: force_at(d) for k, d in depths.items()}
    sel = (-z > 0.2 * MM) & (-z < engage - 0.1 * MM) & (pr[:, 1] < PRESS_F_MAX / PRESS_F_RATE)
    k_fit = float(np.polyfit(-z[sel], fz[sel], 1)[0]) if sel.sum() > 10 else None
    tn = ph("turn")
    turned = float(np.degrees(tn[-1, 2]))
    tsel = (tn[:, 2] > np.radians(10)) & (tn[:, 2] < turn - np.radians(5))
    tau_turn = np.abs(tn[tsel, 4])
    lg, rest = ph("let_go"), ph("rest")
    res = {"asset": asset, "variant": v.name, "type": "push", "dt": dt,
           "unpressed_try": {"drive_target_deg": 15.0, "rotation_deg": round(float(np.degrees(np.abs(tr[:, 2]).max())),
                                                                              3),
                             "torque_applied_Nm": round(float(np.abs(tr[:, 4]).max()), 3)},
           "press_force_N": curve, "press_rate_fit_N_per_m": round(k_fit, 1) if k_fit else None,
           "press_depth_reached_mm": round(float(-z.min() / MM), 3),
           "pressed_turn_deg": round(turned, 2),
           "pressed_turning_torque_Nm": [round(float(tau_turn.mean()), 4), round(float(tau_turn.max()), 4)]
           if len(tau_turn) else None,
           "pressed_turning_torque_median_Nm": round(float(np.median(tau_turn)), 4) if len(tau_turn) else None,
           "released_at_90": {"press_mm": round(float(-lg[-1, 5] / MM), 3), "angle_deg": round(float(np.degrees(
               lg[-1, 2])), 2)},
           "returned_to_0": {"press_mm": round(float(-rest[-1, 5] / MM), 3),
                             "angle_deg": round(float(np.degrees(rest[-1, 2])), 2)},
           "rest_press_mm_at_start": round(float(-ph("settle")[-1, 5] / MM), 4),
           "finite": bool(np.isfinite(R).all()), "ms_per_step": round(ms, 3)}
    ref = REFERENCE[asset]
    knob = "flat" if v.name.startswith("flat") else "round"
    k2 = 2 * v.params["k_push_half_N_per_m"]
    res["spring_law_N"] = {k: round(k2 * d, 3) for k, d in depths.items()}
    res["deviation"] = {
        "unpressed_rotation_deg": round(res["unpressed_try"]["rotation_deg"] - ref["unpressed_rotation_deg"][knob], 3),
        "press_force_vs_spring_law": {k: _dev(curve[k], res["spring_law_N"][k]) for k in depths},
        "press_force_vs_contactbench": {
            k: _dev(curve[k], np.mean(r) if isinstance(r, list) else (r[knob] if isinstance(r, dict) else r))
            for k, r in ref["press_force_N"].items()},
        "press_rate_vs_2k": _dev(k_fit, k2),
        "pressed_turning_torque": _dev(res["pressed_turning_torque_Nm"][0] if tau_turn.size else None,
                                       ref["pressed_turning_torque_Nm"][knob]),
        "pressed_turning_torque_vs_coulomb": _dev(res["pressed_turning_torque_Nm"][0] if tau_turn.size else None,
                                                  info["coulomb_pressed_turn_Nm"])}
    res["pass"] = bool(res["finite"] and res["unpressed_try"]["rotation_deg"] < 3.0 and turned > 85.0
                       and res["released_at_90"]["press_mm"] > info["gate_engagement_mm"] - 0.6
                       and abs(res["released_at_90"]["angle_deg"] - 90.0) < 3.0
                       and res["returned_to_0"]["press_mm"] < 0.3 and abs(res["returned_to_0"]["angle_deg"]) < 3.0)
    res["reference"] = {k: (x[knob] if isinstance(x, dict) and knob in x else x) for k, x in ref.items()}
    header = "phase,t,angle_rad,omega,tau_Nm,z_m,vz,press_force_N,plate_mx_mm,plate_px_mm"
    return {**res, "phases": names, "curve": R, "header": header}


# ── mechanism laws without contact ────────────────────────────────────────────────────────────────────────────────
def law(asset: str = "dial", variant: str = "flat", dt: float = 1e-3, backend: str = "cpu",
        xml: str | None = None) -> dict:
    """Standard / snap: a slow outward force ramp on pad_0 lifts it off the hub (force > preload k q0): the line
    force = k (deflection from the CAD pose) - preload gives k_pad and the preload, then the outer stop.  The lift-off
    force is the ramp force when the pad has left the hub by 0.02 mm, less k * 0.02 mm.  Push: a downward force ramp
    on each plate (away from the knob) gives k_push and the plate stop; 40 N down on the knob slide gives the press
    stroke (the bore on the post)."""
    gs, v, scene, ent = load(asset, variant, dt, backend, gravity=False, xml=xml)
    info, prm = v.entry["info"], v.params
    rows = []
    t0 = time.time()
    out = {"asset": v.asset, "variant": v.name, "dt": dt}
    if info["type"] in ("standard", "snap"):
        k, q0 = prm["k_pad_N_per_m"], info["pad_preload_mm"] * MM
        d = ent.get_joint(v.joints["pad_0"]).dofs_idx_local[0]
        f_pre = -k * q0
        f_max = k * (q0 + 2.4e-3)                  # past the outer stop (2 mm from the CAD pose)
        n_ramp, n_hold = int(round(3.0 / dt)), int(round(0.3 / dt))
        seq = np.concatenate([np.zeros(n_hold), np.linspace(0.0, f_max, n_ramp), np.full(n_hold, f_max)])
        for i, f in enumerate(seq):
            ent.control_dofs_force([f_pre + f], [d])
            scene.step()
            rows.append([i * dt, f, float(ent.get_dofs_position([d]).cpu().numpy().reshape(-1)[0])])
        a = np.asarray(rows)
        defl = a[:, 2] + q0                         # from the CAD pose (spring rest)
        free = (a[:, 2] > 0.1 * MM) & (defl < 1.9 * MM) & (np.arange(len(a)) < n_hold + n_ramp)
        kf, c = np.polyfit(defl[free], a[free, 1] + f_pre, 1)
        thr = 0.02 * MM
        lift = float(a[np.flatnonzero(a[:, 2] > thr)[0], 1]) - k * thr
        out.update({"k_pad_fit_N_per_m": round(float(kf), 1), "k_pad_N_per_m": k,
                    "preload_fit_N": round(float(-c), 4), "preload_N": round(k * q0, 3),
                    "lift_off_force_N": round(lift, 3),
                    "outer_stop_mm_from_cad": round(float(defl.max() / MM), 4), "outer_stop_ref_mm": 2.0,
                    "deviation": {"k_pad": _dev(kf, k), "preload_fit": _dev(-c, k * q0),
                                  "lift_off_vs_preload": _dev(lift, k * q0),
                                  "outer_stop": _dev(defl.max() / MM, 2.0)}})
        header = "t,force_N,q_m"
    else:
        kh = prm["k_push_half_N_per_m"]
        dp = [ent.get_joint(v.joints[p]).dofs_idx_local[0] for p in ("plate_mx", "plate_px")]
        dl = ent.get_joint(v.joints["press"]).dofs_idx_local[0]
        f_max = kh * 5.0e-3
        n_ramp, n_hold = int(round(3.0 / dt)), int(round(0.3 / dt))
        seq = np.concatenate([np.zeros(n_hold), np.linspace(0.0, f_max, n_ramp), np.full(n_hold, f_max),
                              np.zeros(n_hold)])
        for i, f in enumerate(seq):
            ent.control_dofs_force([-f, -f], dp)
            scene.step()
            rows.append([i * dt, f, *ent.get_dofs_position(dp).cpu().numpy().reshape(-1)])
        a = np.asarray(rows)
        fits = []
        for j in range(2):
            sel = (-a[:, 2 + j] > 0.2 * MM) & (-a[:, 2 + j] < 4.3 * MM) & (np.arange(len(a)) < n_hold + n_ramp)
            fits.append(float(np.polyfit(-a[sel, 2 + j], a[sel, 1], 1)[0]))
        # knob slide: 40 N down (above the springs' 27.6 N at the stop), the bore bottoms on the post
        ent.control_dofs_force([0.0, 0.0], dp)
        zs = []
        for i in range(int(round(1.0 / dt))):
            ent.control_dofs_force([-PRESS_F_MAX * min(1.0, (i + 1) * dt / 0.5)], [dl])
            scene.step()
            zs.append(float(ent.get_dofs_position([dl]).cpu().numpy().reshape(-1)[0]))
        out.update({"k_push_fit_N_per_m": [round(x, 1) for x in fits], "k_push_half_N_per_m": kh,
                    "plate_stop_mm": [round(float(-a[:, 2 + j].min() / MM), 4) for j in range(2)],
                    "plate_stop_ref_mm": 4.5, "plate_return_mm": [round(float(a[-1, 2 + j] / MM), 4) for j in range(2)],
                    "knob_stroke_mm": round(float(-min(zs) / MM), 4), "knob_stroke_ref_mm": info["press_stroke_mm"],
                    "deviation": {"k_push": [_dev(x, kh) for x in fits],
                                  "plate_stop": [_dev(-a[:, 2 + j].min() / MM, 4.5) for j in range(2)],
                                  "knob_stroke": _dev(-min(zs) / MM, info["press_stroke_mm"])}})
        header = "t,force_N,plate_mx_m,plate_px_m"
    out["finite"] = bool(np.isfinite(np.asarray(rows)).all())
    out["ms_per_step"] = round(1e3 * (time.time() - t0) / len(rows), 3)
    return {**out, "curve": np.asarray(rows), "header": header}


# ── CLI ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def write(r: dict, probe: str, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{probe}_{r['asset']}_{r['variant']}_dt{r['dt']:g}{r.get('tag', '')}"
    curve, header = r.pop("curve"), r.pop("header")
    np.savetxt(out / f"{stem}.csv", curve, delimiter=",", header=header, comments="", fmt="%.7g")
    (out / f"{stem}.json").write_text(json.dumps(_jsonable(r), indent=1))
    return out / stem


def summary(out: Path) -> str:
    lines = []
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        dev = r.get("deviation", {})
        keys = {"hub": ["breakaway_torque_Nm", "turning_torque_median_Nm", "turning_torque_p5_p95_Nm",
                        "peak_turning_torque_Nm", "peak_turning_torque_20ms_Nm", "detents_deg", "detent_spacing_deg",
                        "pad_deflection_mm_seated_peak", "released_20deg_off_detent_ends_at_deg",
                        "drift_after_release_deg", "pass"],
                "push": ["unpressed_try", "press_force_N", "pressed_turning_torque_Nm", "released_at_90",
                         "returned_to_0", "pass"],
                "law": ["k_pad_fit_N_per_m", "preload_fit_N", "lift_off_force_N", "outer_stop_mm_from_cad",
                        "k_push_fit_N_per_m", "plate_stop_mm", "knob_stroke_mm"]}[f.name.split("_")[0]]
        vals = {k: r[k] for k in keys if k in r}
        lines.append(f"{f.stem}: {json.dumps(vals)}\n    deviation: {json.dumps(dev)}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", choices=["hub", "push", "law", "summary"])
    ap.add_argument("--asset", default="dial")
    ap.add_argument("--variant", default="flat")
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--knob-armature", type=float, default=None, help="override the knob rotation armature")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--xml", default=None, help="experiments: another MJCF file for the variant")
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.probe == "summary":
        print(summary(a.out))
        return
    if a.probe == "hub":
        r = hub(a.asset, a.variant, a.dt, a.backend, a.knob_armature, a.xml)
    elif a.probe == "push":
        r = push(a.variant, a.dt, a.backend, a.knob_armature, a.xml)
    else:
        r = law(a.asset, a.variant, a.dt, a.backend, a.xml)
    r["tag"] = a.tag
    stem = write(r, a.probe, a.out)
    print(json.dumps(_jsonable({k: x for k, x in r.items() if k not in ("phases",)}), indent=1))
    print(f"wrote {stem}.csv / .json")


if __name__ == "__main__":
    main()
