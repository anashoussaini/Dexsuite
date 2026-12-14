"""Force probes of the generated ContactBench mechanisms in Genesis 0.4.3, mirroring ContactBench's bench tests.

Each probe builds a small scene (the asset, a probe body, no robot), drives the probe the way ContactBench's
``examples/force_response`` and ``force-bench kit check`` do, and returns the measured curve and summary numbers;
``tests/contactbench`` compares them with ContactBench's model and with the paper's measurements.

    python -m scripts.assets.contactbench.probes door_push --variant s10-u60-handle1 --dt 5e-4 --out /tmp/door.csv

Probes run on the CPU backend by default (small scenes, one environment): ``--backend gpu`` to change.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dexsuite.utils import contactbench as cb  # noqa: E402
from scripts.assets.contactbench.mjcf import SOLIMP  # noqa: E402

_GS = {"init": None}


def init(backend: str = "cpu", precision: str = "32"):
    import genesis as gs

    if _GS["init"] is None:
        gs.init(backend=gs.cpu if backend == "cpu" else gs.gpu, precision=precision, logging_level="warning")
        _GS["init"] = backend
    return gs


def make_scene(gs, dt: float, gravity: bool = False, timeconst: float | None = None, **rigid):
    return gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=1, gravity=(0.0, 0.0, -9.81 if gravity else 0.0)),
        rigid_options=gs.options.RigidOptions(enable_joint_limit=True, use_gjk_collision=True,
                                              constraint_timeconst=max(timeconst or 0.0, 2.0 * dt), **rigid),
        show_viewer=False)


def slide_probe_xml(path: Path, p0, axis, radius: float, mass: float, mu: float, travel=(-0.01, 0.1)) -> Path:
    path.write_text(f"""<mujoco model="probe"><compiler angle="radian" autolimits="true"/><worldbody>
  <body name="probe_base" pos="{p0[0]:.7g} {p0[1]:.7g} {p0[2]:.7g}">
    <body name="probe_tip"><joint name="probe" type="slide" axis="{axis[0]:g} {axis[1]:g} {axis[2]:g}"
        range="{travel[0]:g} {travel[1]:g}"/>
      <inertial pos="0 0 0" mass="{mass:g}" diaginertia="5e-7 5e-7 5e-7"/>
      <geom name="probe_tip" type="sphere" size="{radius:g}" friction="{mu:g} 0.005 0.0001"
            solimp="{SOLIMP}"/></body></body>
</worldbody></mujoco>""")
    return path


# ── door handle: paper Fig. 7 / examples/force_response/probe_door_handle.py ─────────────────────────────────────
PUSH_R, PUSH_LEN, SPEED, SPHERE_R, GAP0 = 0.085, 0.062, 0.010, 0.005, 0.001


def handle_bar_face(v: cb.Variant) -> tuple[float, float]:
    """The lever bar's -x face at PUSH_R from the spindle, and its mid-height (module frame), from the grip hull."""
    grip = v.entry["grip_part"]
    bar = trimesh.load(cb.ROOT / v.asset / "meshes" / "collision" / f"{grip}_grip" / "00.obj", force="mesh")
    pts = bar.vertices
    # the hull's vertices are the bar's: sample its surface for points near the push line
    s, _ = trimesh.sample.sample_surface_even(bar, 20000, seed=0)
    pts = np.vstack([pts, s])
    at = pts[np.abs(pts[:, 1] - PUSH_R) < 0.003]
    return float(at[:, 0].min()), float(0.5 * (at[:, 2].min() + at[:, 2].max()))


def door_push(variant: str = "s5-u60-handle1", dt: float = 5e-4, mu: float | None = None, backend: str = "cpu",
              speed: float = SPEED, push_len: float = PUSH_LEN, preload: bool = True, settle: float = 0.2,
              hold: float = 0.3, noslip: int = 0, dmax: float | None = None, probe_kp: float = 4.0e4,
              probe_kv: float = 60.0, timeconst: float | None = None) -> dict:
    """Push the handle's lever bar with a 5 mm sphere on a stiff slide along +x, PUSH_R from the spindle, ``push_len``
    at ``speed``; the force is the sphere's contact force along the push (a wrist F/T reading).  ``mu`` overrides the
    friction of both bodies (Genesis combines a pair's friction as the max of the two)."""
    gs = init(backend)
    v = cb.variant("doorknob_module", variant)
    x_face, z_mid = handle_bar_face(v)
    p0 = np.array([x_face - SPHERE_R - GAP0, PUSH_R, z_mid])
    tmp = Path(tempfile.mkdtemp(prefix="cb_probe_"))
    scene = make_scene(gs, dt, timeconst=timeconst, **({"noslip_iterations": noslip} if noslip else {}))
    mod = scene.add_entity(cb.morph(v))
    pus = scene.add_entity(gs.morphs.MJCF(file=str(slide_probe_xml(tmp / "pusher.xml", p0, (1, 0, 0), SPHERE_R, 0.05,
                                                                    0.3))))
    scene.build()
    if mu is not None:
        mod.set_friction(max(mu, 1e-2))
        pus.set_friction(max(mu, 1e-2))
    sol0 = mod.geoms[0].sol_params.cpu().numpy().tolist()
    if dmax is not None:
        for e in (mod, pus):
            for g in e.geoms:
                sp = g.sol_params.cpu().numpy().copy()
                sp[2] = sp[3] = dmax
                g.set_sol_params(sp)
    if preload:
        cb.apply_dof_forces(mod, v)
    kdof = mod.get_joint(v.joints["knob"]).dofs_idx_local[0]
    ldof = mod.get_joint(v.joints["latch"]).dofs_idx_local[0]
    pdof = pus.get_joint("probe").dofs_idx_local[0]
    pus.set_dofs_kp([probe_kp], [pdof])
    pus.set_dofs_kv([probe_kv], [pdof])
    tip = pus.get_link("probe_tip").idx_local
    n = int(round((settle + push_len / speed + hold) / dt))
    rows = []
    t0 = time.time()
    for i in range(n):
        t = (i + 1) * dt
        tgt = min(push_len, speed * max(0.0, t - settle))
        pus.control_dofs_position([tgt], [pdof])
        scene.step()
        if i % max(1, int(round(0.005 / dt))) == 0 or i == n - 1:
            f = pus.get_links_net_contact_force()[tip].cpu().numpy()
            q = mod.get_dofs_position([kdof, ldof]).cpu().numpy()
            pq = float(pus.get_dofs_position([pdof]).cpu().numpy()[0])
            rows.append((t, tgt * 1e3, pq * 1e3, -float(f[0]), float(np.degrees(-q[0])), float(q[1] * 1e3)))
    wall = time.time() - t0
    a = np.array(rows)
    prm = v.params
    th = np.radians(a[:, 4])
    tau = prm["tau0_Nm"] * preload + prm["K_Nm_per_rad"] * th
    contact = a[:, 3] > 0.05
    out = {"variant": v.name, "dt": dt, "mu": mu, "dmax": dmax, "noslip": noslip, "geom_sol_params_default": sol0,
           "K": prm["K_Nm_per_rad"], "tau0": prm["tau0_Nm"],
           "steps": n, "wall_s": round(wall, 1), "ms_per_step": round(1e3 * wall / n, 3),
           "F_max": float(a[:, 3].max()), "lever_deg_max": float(a[:, 4].max()),
           "latch_mm_max": float(a[:, 5].max()), "finite": bool(np.isfinite(a).all())}
    if contact.sum() > 5:
        out["gear_mm_per_rad"] = float(np.polyfit(th[contact], a[contact, 5], 1)[0])
        # quasi-static reference: frictionless contact, x-component F = tau cos^2(theta) / R
        ref = tau * np.cos(th) ** 2 / PUSH_R
        sel = contact & (a[:, 1] > 5.0) & (a[:, 1] < push_len * 1e3 - 1.0)
        out["frictionless_rel_err"] = float(np.median(np.abs(a[sel, 3] - ref[sel]) / ref[sel])) if sel.any() else None
    out["curve"] = a
    return out


def door_spindle(variant: str = "s5-u60-handle1", dt: float = 1e-3, backend: str = "cpu", ramp_s: float = 4.0,
                 overdrive: float = 0.2) -> dict:
    """The mechanism law without contact: a torque on the spindle, ramped slowly from 0 to past what holds the lever
    on its stop (the preload + K x stop + ``overdrive``) and back, plays the role of ContactBench's probe motor.  The
    quasi-static equilibrium is T = tau0 + K theta between the stops: line fits of the opening and the closing ramp,
    averaged, give K and tau0 (velocity terms cancel); the latch travel against theta gives the gear ratio."""
    gs = init(backend)
    v = cb.variant("doorknob_module", variant)
    prm = v.params
    scene = make_scene(gs, dt)
    mod = scene.add_entity(cb.morph(v))
    scene.build()
    kdof = mod.get_joint(v.joints["knob"]).dofs_idx_local[0]
    ldof = mod.get_joint(v.joints["latch"]).dofs_idx_local[0]
    tau0, K, stop = prm["tau0_Nm"], prm["K_Nm_per_rad"], prm["stop_rad"]
    t_max = tau0 + K * stop + overdrive
    n_ramp = int(round(ramp_s / dt))
    n_hold = int(round(0.3 / dt))
    seq = np.concatenate([np.zeros(n_hold), np.linspace(0, t_max, n_ramp), np.full(n_hold, t_max),
                          np.linspace(t_max, 0, n_ramp), np.zeros(n_hold)])
    rows = []
    t0 = time.time()
    for i, T in enumerate(seq):
        mod.control_dofs_force([tau0 - T], [kdof])          # preload toward rest (+z), opening torque T (-z)
        scene.step()
        if i % max(1, int(round(0.004 / dt))) == 0:
            q = mod.get_dofs_position([kdof, ldof]).cpu().numpy()
            rows.append((i * dt, T, -float(q[0]), float(q[1])))
    wall = time.time() - t0
    a = np.array(rows)
    t, T, th, x = a.T
    phase_open = (t > n_hold * dt) & (t < (n_hold + n_ramp) * dt)
    phase_close = (t > (2 * n_hold + n_ramp) * dt) & (t < (2 * n_hold + 2 * n_ramp) * dt)
    inner = (th > np.radians(3)) & (th < stop - np.radians(3))

    def fit(sel):
        k, c = np.polyfit(th[sel], T[sel], 1)
        return c, k

    o, c = fit(phase_open & inner), fit(phase_close & inner)
    gear = float(np.polyfit(th[inner], x[inner], 1)[0])
    held = th[(T < tau0 - 0.02) & (phase_open | phase_close)]
    return {"variant": v.name, "dt": dt, "K": K, "tau0": tau0, "stop_deg": float(np.degrees(stop)),
            "K_fit": 0.5 * (o[1] + c[1]), "tau0_fit": 0.5 * (o[0] + c[0]), "open_fit": o, "close_fit": c,
            "stop_reached_deg": float(np.degrees(th.max())), "held_on_rest_deg_max": float(np.degrees(np.abs(held).max()))
            if len(held) else None, "gear_m_per_rad": gear, "pitch_radius_m": prm["pitch_radius_mm"] * 1e-3,
            "final_deg": float(np.degrees(th[-1])), "finite": bool(np.isfinite(a).all()),
            "ms_per_step": round(1e3 * wall / len(seq), 3), "curve": a}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", choices=["door_push", "door_spindle"])
    ap.add_argument("--variant", default="s5-u60-handle1")
    ap.add_argument("--dt", type=float, default=5e-4)
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--noslip", type=int, default=0)
    ap.add_argument("--dmax", type=float, default=None)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--probe-kp", type=float, default=4.0e4, help="door_push: the tip's position gain (N/m)")
    ap.add_argument("--probe-kv", type=float, default=60.0, help="door_push: the tip's velocity gain (N s/m)")
    ap.add_argument("--timeconst", type=float, default=None, help="door_push: contact time constant (s; default 2 dt)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.probe == "door_spindle":
        r = door_spindle(a.variant, a.dt, a.backend)
    else:
        r = door_push(a.variant, a.dt, a.mu, a.backend, noslip=a.noslip, dmax=a.dmax, probe_kp=a.probe_kp,
                      probe_kv=a.probe_kv, timeconst=a.timeconst)
    curve = r.pop("curve")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    header = {"door_push": "t,target_mm,push_mm,force_N,lever_deg,latch_mm",
              "door_spindle": "t,torque_Nm,theta_rad,latch_m"}[a.probe]
    np.savetxt(a.out, curve, delimiter=",", header=header, comments="")
    a.out.with_suffix(".json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
