"""Probes of the installed threaded pairs (``mechanisms/thread.py``) in Genesis 0.4.3 (CPU), against the CAD and
ContactBench.

    python -m scripts.assets.contactbench.probes_thread --sweep [--jobs 14] [--out DIR]
    python -m scripts.assets.contactbench.probes_thread --one travel|seat <static asset> <variant> <installed key> <dt>

travel (every installed file; physics_notes 9.2's check): settle 0.5 s seated without and with the hook, then a
       velocity servo unscrews the part to the thread end: travel per turn (fit of slide vs hinge) against the CAD
       lead, turns from the seat to the slide's upper limit against the CAD disengagement and the kit's label, drift
       while settling, cost per step.
seat   (one file per pair kind, dt 0.5 / 1 / 2 ms): tighten (servo, then the hand's torque ramped to its limit on the
       seat), release, ContactBench's holding probe (5 mN.m for 1 s each way), a breakaway ramp, the running torque
       up and down the thread under the part's weight and under a 5 N axial press, the preload ratchet under a held
       stall torque; each against the friction law's prediction from the CAD thread form (Coulomb pairs) or
       ContactBench's ThreadModel constants (the screw), plus the seated position.  The screw also runs ContactBench's
       loosen start (seated with LOOSE_PRELOAD0 of breakaway).

Results: one JSON line per job (stdout), collected by --sweep into ``<out>/results.jsonl``, ``summary.csv``,
``summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

OUT_DEFAULT = Path(__file__).resolve().parents[3] / "outputs" / "contactbench" / "probes" / "thread"
SEAT_PAIRS = [("bottle-1", "t2", "installed"), ("bottle-1", "t4", "installed"),
              ("lightbulb-slot", "t2", "installed-lightbulb_1-d55"), ("bolt", "l7", "installed-nut"),
              ("toy-assembly-block", "", "installed-bolt-llong-nut"), ("toy-assembly-block", "", "installed-screw-l6p5")]
DTS = (0.0005, 0.001, 0.002)
TAU_DRIVE = {"cap": 0.05, "bulb": 0.05, "nut": 0.02, "nut_block": 0.02, "screw": 0.030}   # screw: ContactBench TAU_TIGHT
F_PRESS = 5.0


def manifest_entry(skey: str, svar: str, key: str) -> tuple[dict, Path]:
    from .build import OUT

    m = json.loads((OUT / "manifest.json").read_text())
    e = m["assets"][skey]["variants"][svar]["installed"][key]
    return e, OUT / skey.replace("-", "_") / e["file"]


class Rig:
    """One installed file in a scene of its own, the hook around every step, a torque-limited velocity servo."""

    def __init__(self, gs, entry: dict, path: Path, dt: float, hook: bool = True):
        from . import probes as P
        from .mechanisms import thread as T

        self.T, self.e, self.dt = T, entry, dt
        self.scene = P.make_scene(gs, dt, gravity=True)
        self.ent = self.scene.add_entity(gs.morphs.MJCF(file=str(path)))
        self.scene.build()
        self.hook = T.ThreadFriction(self.scene, self.ent, entry) if hook else None
        jn = entry["joints"]
        self.jz = self.ent.get_joint(jn["slide"]).dofs_idx_local[0]
        self.jq = self.ent.get_joint(jn["hinge"]).dofs_idx_local[0]
        mv = entry["bodies"][next(k for k, b in entry["bodies"].items() if not b["fixed"])]
        self.L = entry["thread"]["L_m_per_rad"]
        self.m = mv["mass"]
        self.I = mv["I_axis"] + entry["conditioning"]["hinge_armature"] + self.m * self.L ** 2
        self.kv = 0.3 * self.I / dt
        self.ti = 0.0
        self.t = 0.0

    def state(self):
        z, q = self.ent.get_dofs_position([self.jz, self.jq]).cpu().numpy()
        w = float(self.ent.get_dofs_velocity([self.jq]).cpu().numpy()[0])
        return float(z), float(q), w

    def servo(self, omega: float, tau_max: float) -> float:
        """PI velocity servo (the hand): proportional gain at the explicit stability limit 0.3 I / dt, integral gain
        0.05 N.m per rad/s per s (it winds the torque up until the part turns), clamped to +-tau_max."""
        err = omega - self.state()[2]
        self.ti = float(np.clip(self.ti + 0.05 * err * self.dt, -tau_max, tau_max))
        return float(np.clip(self.kv * err + self.ti, -tau_max, tau_max))

    def reset_servo(self) -> None:
        self.ti = 0.0

    def step(self, tau: float = 0.0, f_axial: float = 0.0) -> None:
        if self.hook is not None:
            self.hook.pre_step()
        self.ent.control_dofs_force(np.array([tau, f_axial]), [self.jq, self.jz])
        self.scene.step()
        if self.hook is not None:
            self.hook.post_step()
        self.t += self.dt

    @property
    def F(self) -> float:
        return float(abs(self.hook.F[0])) if self.hook is not None else 0.0


def _settle(rig: Rig, seconds: float) -> dict:
    z0, q0, _ = rig.state()
    zs = []
    for _ in range(int(seconds / rig.dt)):
        rig.step()
        zs.append(rig.state()[0])
    z, q, _ = rig.state()
    return {"drift_um": 1e6 * (z - z0), "z_min_um": 1e6 * min(zs), "rot_deg": float(np.degrees(q - q0)),
            "finite": bool(np.isfinite([z, q]).all())}


def probe_travel(gs, e: dict, path: Path, dt: float) -> dict:
    out = {"probe": "travel", "file": path.name, "kind": e["kind"], "dt": dt}
    rig0 = Rig(gs, e, path, dt, hook=False)
    out["settle_nohook"] = _settle(rig0, 0.5)
    rig = Rig(gs, e, path, dt)
    out["settle_hook"] = _settle(rig, 0.5)
    th = e["thread"]
    z_dis = th["disengage_rise_mm"] * 1e-3
    omega = 6.0
    T_max = th["disengage_turns"] * 2 * np.pi / omega * 1.6 + 1.0
    rows, t0, n = [], time.time(), 0
    q_start = rig.state()[1]
    t_top = None
    while rig.t < 0.5 + T_max:
        tau = rig.servo(omega, 0.3)
        rig.step(tau)
        n += 1
        z, q, w = rig.state()
        rows.append((z, q, w, tau))
        if t_top is None and z >= z_dis - 2e-6:
            t_top = len(rows)
        if t_top is not None and len(rows) - t_top > int(0.2 / dt):
            break
    out["ms_per_step_hook"] = 1e3 * (time.time() - t0) / max(n, 1)
    a = np.array(rows)
    z, q = a[:, 0], a[:, 1] - q_start
    sel = (z > 0.1 * z_dis) & (z < 0.9 * z_dis)
    lead = float(np.polyfit(q[sel], z[sel], 1)[0] * 2 * np.pi * 1e3) if sel.sum() > 5 else float("nan")
    turns = float(q[t_top - 1] / (2 * np.pi)) if t_top else float("nan")
    out.update(lead_mm=lead, lead_cad_mm=th["lead_mm"], lead_dev_pct=100 * (lead / th["lead_mm"] - 1),
               turns=turns, turns_cad=th["disengage_turns"], turns_dev_pct=100 * (turns / th["disengage_turns"] - 1),
               label=th["label_revs"], turns_vs_label_pct=(100 * (turns / th["label_revs"] - 1)
                                                           if th["label_revs"] and e["kind"] in ("cap", "bulb")
                                                           else None),
               slip_um=float(1e6 * np.max(np.abs(z[sel] - rig.L * q[sel]))) if sel.sum() else None,
               reached_top=t_top is not None, finite=bool(np.isfinite(a).all()))
    # cost without the hook (the bare joint model)
    t0 = time.time()
    for _ in range(200):
        rig0.step()
    out["ms_per_step_nohook"] = 1e3 * (time.time() - t0) / 200
    return out


def _tighten(rig: Rig, tau_d: float, hold: float) -> dict | None:
    """Servo down the thread (-3 rad/s, the last 0.3 mm at -0.25 rad/s: ContactBench OMEGA_SEAT), torque-limited at
    ``tau_d``; on the seat the hand ramps its torque to ``tau_d`` in 0.1 s (quasi-static: the seat's period is ~10 ms)
    and holds it.  The seat load 0.1 s after the ramp (the static preload) and after ``hold`` s more."""
    rig.reset_servo()
    t_seat, tau = None, 0.0
    while t_seat is None and rig.t < 60.0:
        z = rig.state()[0]
        tau = rig.servo(-3.0 if z > 3e-4 else -0.25, tau_d)
        rig.step(tau)
        if rig.state()[0] <= 0.0:          # on the seat (the slide's lower limit)
            t_seat = rig.t
    if t_seat is None:
        return None
    tau_a, n = abs(tau), int(round(0.1 / rig.dt))
    for i in range(n):
        rig.step(-(tau_a + (tau_d - tau_a) * (i + 1) / n))
    for _ in range(n):
        rig.step(-tau_d)
    F_static = rig.F
    for _ in range(int(round(hold / rig.dt))):
        rig.step(-tau_d)
    return {"t_seat": t_seat, "F_static": F_static, "F_hold": rig.F}


def _ramp(rig: Rig, sgn: float, rate: float, tau_max: float, f_axial: float = 0.0, w_th: float = 0.005):
    """Torque ramp (N.m/s) on the hinge, sign ``sgn``, from 0: the torque at which the part turns faster than ``w_th``
    rad/s (well above the soft friction's creep, R tau / b < 1e-4 rad/s on the free thread, < 0.05 rad/s seated)."""
    tau = 0.0
    while tau < tau_max:
        tau += rate * rig.dt
        rig.step(sgn * tau, f_axial)
        if sgn * rig.state()[2] > w_th:
            return tau
    return None


def _creep(rig: Rig, tau: float) -> float:
    """The soft friction's creep speed (rad/s) under ``tau`` below breakaway: (1 - d) tc tau / (2 I)."""
    c = rig.e["conditioning"]
    d, tc = float(c["solimp"].split()[1]), float(c["timeconst"])
    return (1 - d) * tc * tau / (2 * (rig.I - rig.m * rig.L ** 2))


def probe_seat(gs, e: dict, path: Path, dt: float) -> dict:
    kind, fr, th = e["kind"], e["friction"], e["thread"]
    out = {"probe": "seat", "file": path.name, "kind": kind, "dt": dt}
    rig = Rig(gs, e, path, dt)
    L, mg = rig.L, rig.m * 9.81
    mt, ms, t0_ = fr["mu_thread_Nm_per_N"], fr["mu_seat_Nm_per_N"], fr["tau0_Nm"]
    tau_d = TAU_DRIVE[kind]
    s0 = min(0.5, 0.5 * th["disengage_turns"])
    F_pred = (tau_d - t0_) / (mt + ms + L)
    # 1. tighten to tau_d (held 0.1 s), release 1 s
    rig.T.set_turns(rig.ent, e, s0)
    r = _tighten(rig, tau_d, 0.0)
    out.update(seated_after_s=r and r["t_seat"], F_static_N=r and r["F_static"], F_static_pred_N=F_pred,
               F_static_dev_pct=r and 100 * (r["F_static"] / F_pred - 1))
    rig.reset_servo()
    q_a = rig.state()[1]
    for _ in range(int(1.0 / dt)):
        rig.step()
    z_b, q_b, _ = rig.state()
    out.update(F_release_N=rig.F, F_mem_N=float(rig.hook.F_mem[0]), creep_release_deg=float(np.degrees(q_b - q_a)),
               seated_z_um=1e6 * z_b, seated_pos_err_mm=abs(z_b) * 1e3)
    # 2. ContactBench's holding probe: 5 mN.m loosen-way 1 s, tighten-way 1 s
    for sgn, name in ((1.0, "probe_loosen_deg"), (-1.0, "probe_tighten_deg")):
        q0 = rig.state()[1]
        for _ in range(int(1.0 / dt)):
            rig.step(sgn * 0.005)
        out[name] = float(np.degrees(rig.state()[1] - q0))
    # 3. breakaway: loosen-way ramp at 50 mN.m/s; against the hook's state (model consistency) and against the drive
    #    torque (the friction law: t0 + (MU_T + MU_S - L) F_pred; the screw: ContactBench's TAU_RUN0 + 0.7 tau_seat)
    pred_now = t0_ + (mt + ms) * max(float(rig.hook.F_mem[0]), rig.F) - L * rig.F
    brk_drive = (t0_ + fr.get("preload_frac", 0.7) * tau_d) if kind == "screw" else t0_ + F_pred * (mt + ms - L)
    brk = _ramp(rig, +1.0, 0.050, 0.5, w_th=max(0.1, 5 * _creep(rig, pred_now)))
    out.update(breakaway_mNm=brk and 1e3 * brk, breakaway_pred_mNm=1e3 * pred_now,
               breakaway_dev_pct=brk and 100 * (brk / pred_now - 1), breakaway_from_drive_pred_mNm=1e3 * brk_drive,
               breakaway_vs_drive_pct=brk and 100 * (brk / brk_drive - 1))
    # 4. running friction on the free thread (mid-way, memory cleared): the torque at which the part starts to turn
    #    under a slow ramp, loosen-way (up) and tighten-way (down), under its own weight and under a 5 N axial press
    for press, tag in ((0.0, ""), (F_PRESS, "_press")):
        for sgn, way in ((1.0, "run_up"), (-1.0, "run_down")):
            rig.T.set_turns(rig.ent, e, 0.5 * th["disengage_turns"])
            rig.hook.reset()
            for _ in range(int(0.2 / dt)):
                rig.step(0.0, -press)
            pred = t0_ + (mt + sgn * L) * (mg + press)
            meas = _ramp(rig, sgn, pred, 3 * pred + 1e-4, f_axial=-press, w_th=max(0.005, 5 * _creep(rig, pred)))
            out.update({f"{way}{tag}_mNm": meas and 1e3 * meas, f"{way}{tag}_pred_mNm": 1e3 * pred,
                        f"{way}{tag}_dev_pct": meas and 100 * (meas / pred - 1)})
    # 5. the stall ratchet: tighten again and hold tau_d 1.5 s (the soft friction creeps under the held torque and
    #    the seat load grows towards tau_d / L)
    rig.T.set_turns(rig.ent, e, s0)
    rig.hook.reset()
    r = _tighten(rig, tau_d, 1.5)
    if r:
        out.update(F_hold_1p5s_N=r["F_hold"], F_hold_dev_pct=100 * (r["F_hold"] / F_pred - 1),
                   ratchet_N_per_s=(r["F_hold"] - r["F_static"]) / 1.5)
    if kind == "screw":
        # 6. ContactBench's loosen start: seated with LOOSE_PRELOAD0 of breakaway
        rig.T.set_turns(rig.ent, e, 0.0)
        rig.hook.reset(preload=fr["loose_preload0_Nm"])
        for _ in range(int(0.3 / dt)):
            rig.step()
        brk = _ramp(rig, +1.0, 0.050, 0.2, w_th=max(0.1, 5 * _creep(rig, 0.03)))
        pred = fr["tau0_Nm"] + fr["loose_preload0_Nm"] - L * rig.F      # ContactBench: TAU_RUN0 + LOOSE_PRELOAD0
        out.update(loose_start_breakaway_mNm=brk and 1e3 * brk, loose_start_pred_mNm=1e3 * pred,
                   loose_start_dev_pct=brk and 100 * (brk / pred - 1))
    out["finite"] = bool(np.isfinite(list(rig.state())).all())
    return out


def _one(argv) -> None:
    probe, skey, svar, key, dt = argv
    from . import probes as P

    gs = P.init("cpu")
    e, path = manifest_entry(skey, svar, key)
    fn = probe_travel if probe == "travel" else probe_seat
    try:
        r = fn(gs, e, path, float(dt))
    except Exception as ex:          # one failing job must not hide the others
        import traceback

        r = {"probe": probe, "file": path.name, "dt": float(dt), "error": repr(ex), "tb": traceback.format_exc()[-1500:]}
    r.update(static_asset=skey, variant=svar, key=key)
    print("RESULT " + json.dumps(r, default=float), flush=True)


def jobs() -> list[tuple]:
    from .build import OUT

    m = json.loads((OUT / "manifest.json").read_text())
    out = []
    for skey, a in m["assets"].items():
        for svar, v in a["variants"].items():
            for key, e in (v.get("installed") or {}).items():
                out.append(("travel", skey, svar, key, "0.002"))
                if (skey, svar, key) in SEAT_PAIRS:
                    out += [("travel", skey, svar, key, str(dt)) for dt in DTS if dt != 0.002]
                    out += [("seat", skey, svar, key, str(dt)) for dt in DTS]
    return out


def sweep(n_jobs: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = jobs()
    env = dict(os.environ)

    def run(j):
        p = subprocess.run([sys.executable, "-m", "scripts.assets.contactbench.probes_thread", "--one", *j],
                           capture_output=True, text=True, env=env, cwd=Path(__file__).resolve().parents[3])
        lines = [ln[7:] for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
        if lines:
            return json.loads(lines[-1])
        return {"probe": j[0], "static_asset": j[1], "variant": j[2], "key": j[3], "dt": float(j[4]),
                "error": "no result", "stderr": p.stderr[-1500:]}

    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        res = list(ex.map(run, todo))
    with open(out_dir / "results.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    keys = ["probe", "static_asset", "variant", "key", "dt", "lead_dev_pct", "turns", "turns_cad", "turns_dev_pct",
            "turns_vs_label_pct", "slip_um", "ms_per_step_hook", "ms_per_step_nohook", "F_static_N", "F_static_pred_N",
            "F_static_dev_pct", "F_hold_1p5s_N", "F_hold_dev_pct", "ratchet_N_per_s", "creep_release_deg", "seated_z_um", "probe_loosen_deg",
            "probe_tighten_deg", "breakaway_mNm", "breakaway_pred_mNm", "breakaway_dev_pct", "breakaway_vs_drive_pct",
            "run_up_mNm", "run_up_dev_pct", "run_down_mNm", "run_down_dev_pct", "run_up_press_mNm",
            "run_up_press_dev_pct", "run_down_press_mNm", "run_down_press_dev_pct", "loose_start_breakaway_mNm",
            "loose_start_dev_pct", "error"]
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in res:
            w.writerow({k: r.get(k) for k in keys})
    trav = [r for r in res if r.get("probe") == "travel" and "error" not in r]
    summ = {"n_jobs": len(res), "errors": [r for r in res if "error" in r],
            "travel": {"max_abs_lead_dev_pct": max(abs(r["lead_dev_pct"]) for r in trav) if trav else None,
                       "max_abs_turns_dev_pct": max(abs(r["turns_dev_pct"]) for r in trav) if trav else None,
                       "max_settle_drift_um": max(max(abs(r["settle_nohook"]["drift_um"]),
                                                      abs(r["settle_hook"]["drift_um"])) for r in trav) if trav else None,
                       "all_reached_top": all(r["reached_top"] for r in trav)},
            "seat": [r for r in res if r.get("probe") == "seat"]}
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ["travel"]), len(summ["errors"]), "errors")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--one", nargs=5, metavar=("PROBE", "ASSET", "VARIANT", "KEY", "DT"))
    ap.add_argument("--jobs", type=int, default=14)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args(argv)
    if a.one:
        _one(a.one)
    elif a.sweep:
        sweep(a.jobs, a.out)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
