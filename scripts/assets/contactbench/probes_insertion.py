"""Probes of the insertion family in Genesis 0.4.3: the outlet with the charging blocks, the USB slot with the USB
sticks, after ContactBench's ``force_bench.kit.mechanisms.outlet`` / ``usb_slot`` (their ``run_probe``, docstrings
and probe figure: the reference numbers, :data:`REFERENCE`).

    python -m scripts.assets.contactbench.probes_insertion pad_law --variant f0p85 --dt 2e-3
    python -m scripts.assets.contactbench.probes_insertion outlet_insert --variant f0p85 --block 3 --dt 1e-3
    python -m scripts.assets.contactbench.probes_insertion outlet_insert --variant f0p85 --block 2 --seat
    python -m scripts.assets.contactbench.probes_insertion outlet_hold --variant f0p85 --block 3 --mass 0.06
    python -m scripts.assets.contactbench.probes_insertion jaw_law --variant f0p4 --dt 2e-3
    python -m scripts.assets.contactbench.probes_insertion usb_insert --variant f0p4 --stick 1 --dt 1e-3
    python -m scripts.assets.contactbench.probes_insertion usb_hold --variant f0p4 --stick 1 --mass 0.015
    python -m scripts.assets.contactbench.probes_insertion sweep --dts 5e-4 1e-3 2e-3 --jobs 20

pad_law        the outlet alone, no contact: a force on each pad's joint ramped 0 -> past the 3 mm stop -> 0
               (ContactBench's spring: rate, rest on the lower limit, the stop), and a release from 1 mm (the
               conditioned pad's natural frequency and damping ratio).
jaw_law        the same for the USB slot's jaws (66 N/mm, travel -0.2 / +1.2 mm).
outlet_insert  ContactBench's outlet probe: a charging block on a prismatic rail along -z (the block file with its
               free joint replaced; 60 g, drive 6e4 N/m, 1.5 x critical damping), centred in the slots, blade tips
               4 mm above the face, driven in at 10 mm/s after 0.2 s to just short of the seat (seat - 0.6 mm); the
               force is the contact force on the block along +z.  ``--seat``: on to the seat + 0.4 mm with an
               80 N clamp, then held: where the block stops against the CAD seat.
usb_insert     ContactBench's USB probe: a stick on a probe joint along the slot axis and about it (driven: 2e5 N/m,
               300 N.s/m, 80 N clamp; 2 N.m/rad), turned upside down and pushed into the mouth with a 15 N cap (it
               must stop on the key, ~1.5 mm in), withdrawn, turned upright and driven in at 5 mm/s to the seat
               + 0.5 mm, held; force along the slot axis and the jaw openings against depth.
outlet_hold    a FREE charging block (gravity) let go in its seat with the pads open: where the pads close (their
               opening against the indent: the contact takes the rest, fact 6 of the port brief), then pulled out by
               a ramped force (the holding force).  ``--mass`` / ``--armature`` condition the block (``set_mass``,
               which scales the contact weights with the mass / an armature on its free joint's translation).
usb_hold       the same for a free USB stick in the slot.

Conditioning of the probe drives (Genesis integrates the PD stiffness explicitly): the drives keep ContactBench's
stiffness and damping ratio; an armature on the probe joint keeps omega * dt <= :data:`OMEGA_DT` at the probe's dt
(recorded in every result).  CPU backend; CSV + JSON to outputs/contactbench/probes/insertion/ (under the repo).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dexsuite.utils import contactbench as cb  # noqa: E402
from scripts.assets.contactbench.probes import init, make_scene  # noqa: E402

MM = 1e-3
OUT = REPO / "outputs" / "contactbench" / "probes" / "insertion"
OMEGA_DT = 0.8              # probe drives: omega * dt at the probe's dt (armature on the probe joint)

# ── ContactBench's probe protocols ──────────────────────────────────────────────────────────────────────────────
# outlet (force_bench.kit.mechanisms.outlet.add_probe / run_probe)
OUTLET_SPEED = 0.010
OUTLET_MASS = 0.06
OUTLET_KP = 6.0e4
OUTLET_ZETA = 1.5           # kd = 2 sqrt(kp m) 1.5
OUTLET_SHORT = 0.0006       # the stroke stops this short of the seat
SEAT_OVERTRAVEL = 0.0004
SEAT_CLAMP = 80.0
# USB (force_bench.kit.mechanisms.usb_slot.add_probe / run_probe)
USB_MASS = 0.06
USB_KP, USB_KD, USB_EFFORT = 2.0e5, 300.0, 80.0
USB_ANG_KP, USB_ANG_KD = 2.0, 0.004
USB_START_GAP = 0.002
USB_SPEED = 0.005
USB_OVERTRAVEL = 0.0005
F_BLOCK = 15.0
T_TURN = 0.5
SEAT_TOL = 0.0003
USB_PHASES = ("turn", "flip_in", "flip_hold", "back", "insert", "hold")

#: reference numbers.  Outlet: ContactBench's model (quasi-static sliding force 2 mu ke indent), its probe traces
#: (README figure docs/media/readme/variant_forces.jpg, read off the plot: +-1 N, +-0.2 mm) and the paper (Sec. IV-A,
#: Fig. 5(c): printed outlets 8.04-29.26 N, real outlets 5.24-37.18 N).  USB: the MEASURED probe numbers of
#: usb_slot.py's docstring (stick 1, 5 mm/s).
REFERENCE = {
    "outlet": {
        "f0p4": {"ke": 28000.0, "indent_mm": 0.4, "plateau_model_N": 8.96, "plateau_fig_N": 9.0, "peak_fig_N": 16.0,
                 "paper_printed_N": 8.04},
        "f0p7": {"ke": 36700.0, "indent_mm": 0.7, "plateau_model_N": 20.55, "plateau_fig_N": 21.0, "peak_fig_N": 38.0},
        "f0p85": {"ke": 41000.0, "indent_mm": 0.85, "plateau_model_N": 27.88, "plateau_fig_N": 28.0,
                  "peak_fig_N": 83.0, "paper_printed_N": 29.26},
        "f1": {"ke": 45300.0, "indent_mm": 1.0, "plateau_model_N": 36.24, "plateau_fig_N": 36.0, "peak_fig_N": 113.0},
        "contact_depth_fig_mm": 6.8, "peak_depth_fig_mm": 8.5, "travel_mm": 3.0,
    },
    "usb_slot": {
        "f0p2": {"indent_mm": 0.2, "jaw_open_mm": 0.195, "jaw_force_N": 12.9, "peak_N": 12.4, "sliding_N": 10.4},
        "f0p4": {"indent_mm": 0.4, "jaw_open_mm": 0.391, "jaw_force_N": 25.8, "peak_N": 27.6, "sliding_N": 20.6},
        "f0p6": {"indent_mm": 0.6, "jaw_open_mm": 0.586, "jaw_force_N": 38.7, "peak_N": 43.6, "sliding_N": 30.6},
        "ke": 66000.0, "travel_mm": [-0.2, 1.2], "blocked_depth_mm": 1.5, "seat_depth_mm": 12.0,
    },
}
OUTLET_VARIANTS = ("f0p4", "f0p7", "f0p85", "f1")
INSERT_BLOCKS = (3, 5)      # the sweep's force and hold probes: ContactBench's probe block, and block 5 (website)
USB_VARIANTS = ("f0p2", "f0p4", "f0p6")


def _np(x) -> np.ndarray:
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def _quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def drive_armature(kp: float, mass: float, dt: float) -> float:
    """Armature that keeps a PD drive of stiffness ``kp`` on ``mass`` at omega * dt <= OMEGA_DT."""
    return max(0.0, kp * dt * dt / OMEGA_DT ** 2 - mass)


def probe_xml(src: Path, path: Path, pos, quat, joints: list[dict], mass: float | None = None) -> Path:
    """The free asset's file ``src`` with its free joint replaced by ``joints`` (each {"name", "type", "axis" (world),
    "range", "armature", optional "point" (world, a hinge's axis point)}), the body at ``pos`` / ``quat`` (wxyz) and
    its mass set to ``mass`` (inertia scaled with it)."""
    root = ET.parse(src).getroot()
    root.find("compiler").set("meshdir", str(src.parent / "meshes"))
    body = root.find("worldbody/body")
    body.set("pos", " ".join(f"{x:.9g}" for x in pos))
    body.set("quat", " ".join(f"{x:.9g}" for x in quat))
    body.remove(body.find("freejoint"))
    R = _quat_to_mat(quat)
    for k, j in enumerate(joints):
        ax = R.T @ np.asarray(j["axis"], float)
        el = ET.Element("joint", name=j["name"], type=j["type"], axis=" ".join(f"{a:.9g}" for a in ax),
                        range=" ".join(f"{a:.9g}" for a in j["range"]),
                        armature=f"{j.get('armature', 0.0):.9g}")     # Genesis's default armature is 0.1
        if "point" in j:
            el.set("pos", " ".join(f"{a:.9g}" for a in R.T @ (np.asarray(j["point"], float) - np.asarray(pos))))
        body.insert(k, el)
    if mass is not None:
        inert = body.find("inertial")
        m0 = float(inert.get("mass"))
        inert.set("mass", f"{mass:.9g}")
        fi = [float(x) * mass / m0 for x in inert.get("fullinertia").split()]
        inert.set("fullinertia", " ".join(f"{x:.9g}" for x in fi))
    path.write_text(ET.tostring(root, encoding="unicode"))
    return path


def contact_force(ent) -> np.ndarray:
    """Net contact force on all links of ``ent`` (world frame)."""
    return _np(ent.get_links_net_contact_force()).reshape(-1, 3).sum(axis=0)


def _dof(ent, joint: str) -> int:
    return ent.get_joint(joint).dofs_idx_local[0]


#: output interval of the probes' curves: every row is the mean over the steps of one interval.  Genesis's sprung
#: contacts chatter at the step level (a contact dropped for a step, pads alternating step by step at 0.5 ms), so a
#: force sampled every k-th step aliases; the interval mean is what a 1 kHz force sensor would read.
SAMPLE_S = 1e-3
#: the USB probe's force for its 15 N cap: the mean over the last SMOOTH_S (ContactBench reads its force every frame)
SMOOTH_S = 5e-3


class _Mean:
    """Mean of the values added since the last ``pop``."""

    def __init__(self, n: int):
        self.s, self.k = np.zeros(n), 0

    def add(self, x) -> None:
        self.s += x
        self.k += 1

    def pop(self) -> np.ndarray:
        m = self.s / max(1, self.k)
        self.s, self.k = np.zeros_like(self.s), 0
        return m


def moving_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Centred moving mean over ``n`` samples (shorter at the ends)."""
    if n <= 1:
        return np.asarray(x, float)
    c = np.cumsum(np.concatenate([[0.0], x]))
    i = np.arange(len(x))
    lo, hi = np.maximum(0, i - n // 2), np.minimum(len(x), i - n // 2 + n)
    return (c[hi] - c[lo]) / (hi - lo)


# ── mechanism laws: a force ramp on the joints, no contact ───────────────────────────────────────────────────────
def _joint_law(asset: str, variant: str, joints: tuple[str, str], dt: float, f_max: float, ramp_s: float,
               fit_hi: float, release_from: float, backend: str) -> dict:
    gs = init(backend)
    v = cb.variant(asset, variant)
    scene = make_scene(gs, dt)
    ent = scene.add_entity(cb.morph(v))
    scene.build()
    idx = [_dof(ent, v.joints[j]) for j in joints]
    hold = int(round(0.3 / dt))
    n_r = int(round(ramp_s / dt))
    seq = np.concatenate([np.zeros(hold), np.linspace(0.0, f_max, n_r), np.full(hold, f_max),
                          np.linspace(f_max, 0.0, n_r), np.zeros(hold)])
    rows = []
    t0 = time.time()
    for i, F in enumerate(seq):
        ent.control_dofs_force([F, F], idx)
        scene.step()
        if i % max(1, int(round(2e-3 / dt))) == 0 or i == len(seq) - 1:
            q = _np(ent.get_dofs_position(idx)).reshape(-1)
            rows.append((i * dt, F, q[0] / MM, q[1] / MM))
    wall = time.time() - t0
    a = np.array(rows)
    prm = v.params
    ke = float(prm["ke_N_per_m"])
    out = {"asset": asset, "variant": v.name, "dt": dt, "ke": ke, "f_max_N": f_max, "joints": list(joints),
           "ms_per_step": round(1e3 * wall / len(seq), 3), "finite": bool(np.isfinite(a).all())}
    t, F, qa, qb = a.T
    up = (t > hold * dt) & (t < (hold + n_r) * dt)
    down = (t > (2 * hold + n_r) * dt) & (t < (2 * hold + 2 * n_r) * dt)
    for k, (name, q) in enumerate(zip(joints, (qa, qb))):
        sel_u = up & (q > 0.05 * fit_hi) & (q < fit_hi)
        sel_d = down & (q > 0.05 * fit_hi) & (q < fit_hi)
        ku = np.polyfit(q[sel_u] * MM, F[sel_u], 1)
        kd_ = np.polyfit(q[sel_d] * MM, F[sel_d], 1)
        k_fit = 0.5 * (ku[0] + kd_[0])
        out[name] = {"ke_fit": round(float(k_fit), 1), "ke_err": round(float(k_fit / ke - 1.0), 5),
                     "offset_N": round(float(0.5 * (ku[1] + kd_[1])), 4),
                     "q_max_mm": round(float(q.max()), 4), "q_rest_end_mm": round(float(q[-1]), 5),
                     "q_rest_start_mm": round(float(q[int(0.5 * hold * dt / (t[1] - t[0]))]), 5)}
    # release from release_from, no force: the conditioned spring-mass-damper (armature, damping from the file)
    ent.set_dofs_position([release_from, release_from], idx)
    ent.set_dofs_velocity([0.0, 0.0], idx)
    ent.control_dofs_force([0.0, 0.0], idx)
    rel = []
    for i in range(int(round(0.25 / dt))):
        scene.step()
        rel.append(_np(ent.get_dofs_position(idx)).reshape(-1)[0])
    rel = np.asarray(rel)
    arm = float(_np(ent.get_dofs_armature(idx)).reshape(-1)[0])
    kd = float(_np(ent.get_dofs_damping(idx)).reshape(-1)[0])
    mass = float(prm.get("pad_mass_kg", prm.get("jaw_mass_kg", 0.0)))
    om, zeta = float(np.sqrt(ke / (mass + arm))), kd / (2.0 * float(np.sqrt(ke * (mass + arm))))
    tt = dt * np.arange(1, len(rel) + 1)
    ref = release_from * free_response(om, zeta, tt)
    win = tt < 6.0 / om
    out["release"] = {"from_mm": release_from / MM, "omega_rad_s": round(om, 2), "zeta": round(zeta, 3),
                      "rms_err_over_from": round(float(np.sqrt(np.mean((rel[win] - ref[win]) ** 2)) / release_from), 4),
                      "t10_s": _first_below(tt, np.abs(rel), 0.1 * release_from),
                      "t10_expected_s": _first_below(tt, np.abs(ref), 0.1 * release_from),
                      "min_mm": round(float(rel.min() / MM), 4), "end_mm": round(float(rel[-1] / MM), 5)}
    out["armature_kg"] = arm
    out["kd"] = kd
    out["omega_dt"] = round(om * dt, 3)
    out["curve"] = a
    return out


def free_response(om: float, zeta: float, t: np.ndarray) -> np.ndarray:
    """x(t) / x0 of a spring-mass-damper released from rest."""
    if zeta < 1.0 - 1e-6:
        wd = om * np.sqrt(1.0 - zeta * zeta)
        return np.exp(-zeta * om * t) * (np.cos(wd * t) + zeta * om / wd * np.sin(wd * t))
    if zeta <= 1.0 + 1e-6:
        return (1.0 + om * t) * np.exp(-om * t)
    r = om * np.sqrt(zeta * zeta - 1.0)
    s1, s2 = -zeta * om + r, -zeta * om - r
    return (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s2 - s1)


def _first_below(t: np.ndarray, x: np.ndarray, lim: float):
    k = np.nonzero(x < lim)[0]
    return round(float(t[k[0]]), 5) if len(k) else None


def pad_law(variant: str = "f0p85", dt: float = 1e-3, backend: str = "cpu", ramp_s: float = 2.0) -> dict:
    """The outlet's pads: rate, rest, stop (3 mm); force up to ke x 3.5 mm."""
    v = cb.variant("outlet", variant)
    ke = float(v.params["ke_N_per_m"])
    out = _joint_law("outlet", variant, ("pad_wide", "pad_narrow"), dt, ke * 3.5 * MM, ramp_s, 2.8, 1.0 * MM,
                     backend)
    out["reference"] = {"ke": ke, "travel_mm": REFERENCE["outlet"]["travel_mm"]}
    return out


def jaw_law(variant: str = "f0p4", dt: float = 1e-3, backend: str = "cpu", ramp_s: float = 2.0) -> dict:
    """The USB slot's jaws: rate, rest, stop (+1.2 mm); force up to ke x 1.5 mm."""
    v = cb.variant("usb_slot", variant)
    ke = float(v.params["ke_N_per_m"])
    out = _joint_law("usb_slot", variant, ("jaw_right", "jaw_left"), dt, ke * 1.5 * MM, ramp_s, 1.1, 0.4 * MM,
                     backend)
    out["reference"] = {"ke": ke, "travel_mm": REFERENCE["usb_slot"]["travel_mm"]}
    return out


# ── outlet: ContactBench's probe ─────────────────────────────────────────────────────────────────────────────────
def outlet_insert(variant: str = "f0p85", block: int = 3, dt: float = 1e-3, backend: str = "cpu", seat: bool = False,
                  speed: float = OUTLET_SPEED, mass: float = OUTLET_MASS, kp: float = OUTLET_KP,
                  gravity: bool = True, verbose: bool = False, mech_file: Path | None = None) -> dict:
    """ContactBench's outlet probe (module docstring); ``mech_file``: another outlet file (a sensitivity study)."""
    gs = init(backend)
    v = cb.variant("outlet", variant)
    slug = f"charging_block_{block}"
    s = v.entry["info"]["seats"][slug]
    travel = s["travel_mm"] * MM
    stroke = travel + SEAT_OVERTRAVEL if seat else travel - OUTLET_SHORT
    arm = drive_armature(kp, mass, dt)
    kd = OUTLET_ZETA * 2.0 * np.sqrt(kp * (mass + arm))
    tmp = Path(tempfile.mkdtemp(prefix="cb_outlet_"))
    xml = probe_xml(cb.variant(slug).file(), tmp / "probe_block.xml", s["body_pos_approach"], s["quat_wxyz"],
                    [{"name": "probe", "type": "slide", "axis": (0.0, 0.0, -1.0), "range": (-0.005, stroke + 0.002),
                      "armature": arm}], mass=mass)
    scene = make_scene(gs, dt, gravity=gravity)
    outlet = scene.add_entity(cb.morph(v) if mech_file is None else gs.morphs.MJCF(file=str(mech_file)))
    plug = scene.add_entity(gs.morphs.MJCF(file=str(xml)))
    scene.build()
    pdof = _dof(plug, "probe")
    pads = [_dof(outlet, v.joints[j]) for j in ("pad_wide", "pad_narrow")]
    plug.set_dofs_kp([kp], [pdof])
    plug.set_dofs_kv([kd], [pdof])
    if seat:
        plug.set_dofs_force_range([-SEAT_CLAMP], [SEAT_CLAMP], [pdof])
    t_end = 0.2 + stroke / speed + (0.6 if seat else 0.4)
    n = int(round(t_end / dt))
    every = max(1, int(round(SAMPLE_S / dt)))
    rows = []
    acc = _Mean(7)
    t0 = time.time()
    for i in range(n):
        t = (i + 1) * dt
        tgt = min(stroke, speed * max(0.0, t - 0.2))
        plug.control_dofs_position([tgt], [pdof])
        scene.step()
        q = float(_np(plug.get_dofs_position([pdof])).reshape(-1)[0])
        f = contact_force(plug)
        pq = _np(outlet.get_dofs_position(pads)).reshape(-1)
        acc.add([q, f[2], f[0], f[1], pq[0], pq[1], f[2] <= 0.0])
        if (i + 1) % every == 0 or i == n - 1:
            m = acc.pop()
            rows.append((t, tgt / MM, m[0] / MM, m[1], m[2], m[3], m[4] / MM, m[5] / MM, m[6]))
            if verbose and i % int(round(0.1 / dt)) == 0:
                print(f"t {t:.2f} depth {m[0] / MM:.3f} F {m[1]:.2f} pads {m[4:6] / MM}", flush=True)
    wall = time.time() - t0
    a = np.array(rows)
    prm = v.params
    out = summarize_outlet(a, prm, s, stroke, seat)
    out.update({"variant": v.name, "block": block, "dt": dt, "seat_mode": seat, "steps": n, "wall_s": round(wall, 1),
                "ms_per_step": round(1e3 * wall / n, 3), "gravity": gravity,
                "drive": {"kp": kp, "kd": round(kd, 2), "mass": mass, "armature": round(arm, 6),
                          "omega_dt": round(float(np.sqrt(kp / (mass + arm)) * dt), 3)},
                "pad_conditioning": prm.get("conditioning"), "reference": REFERENCE["outlet"].get(v.name)})
    out["curve"] = a
    return out


OUTLET_CSV = "t,target_mm,depth_mm,force_z_N,force_x_N,force_y_N,pad_wide_mm,pad_narrow_mm,zero_force_steps"


def summarize_outlet(a: np.ndarray, prm: dict, seat: dict, stroke: float, seat_mode: bool) -> dict:
    t, tgt, depth, F, Fx, Fy, pw, pn, zero = a.T
    indent = float(prm["indent_mm"])
    ref = 2.0 * float(prm["mu"]) * float(prm["ke_N_per_m"]) * indent * MM
    on = np.nonzero(F > 0.5)[0]
    i_pk = int(np.argmax(F))
    F10 = moving_mean(F, max(1, int(round(0.01 / (t[1] - t[0])))))
    i_pk10 = int(np.argmax(F10))
    out = {"stroke_mm": round(stroke / MM, 3), "travel_to_seat_mm": seat["travel_mm"],
           "contact_depth_mm": round(float(depth[on[0]]), 3) if len(on) else None,
           "peak_N": round(float(F.max()), 3), "peak_depth_mm": round(float(depth[i_pk]), 3),
           "peak_10ms_N": round(float(F10.max()), 3), "peak_10ms_depth_mm": round(float(depth[i_pk10]), 3),
           "plateau_ref_N": round(ref, 3), "finite": bool(np.isfinite(a).all())}
    hi = min(stroke / MM - 1.0, seat["travel_mm"] - 1.0)
    sel = (depth > 11.0) & (depth < hi) & (tgt < stroke / MM - 1e-6)
    if sel.sum() > 10:
        pl = float(F[sel].mean())
        out.update(plateau_N=round(pl, 3), plateau_std_N=round(float(F[sel].std()), 3),
                   plateau_err=round(pl / ref - 1.0, 4), zero_force_step_frac=round(float(zero[sel].mean()), 4),
                   pad_open_mm=[round(float(pw[sel].mean()), 4), round(float(pn[sel].mean()), 4)],
                   lateral_N=[round(float(Fx[sel].mean()), 3), round(float(Fy[sel].mean()), 3)])
        out["pad_open_over_indent"] = [round(x / indent, 4) for x in out["pad_open_mm"]]
        out["plateau_from_pads_N"] = round(float(prm["mu"]) * float(prm["ke_N_per_m"]) * MM
                                           * (float(pw[sel].mean()) + float(pn[sel].mean())), 3)
    out["force_at_depth_N"] = {f"{d:g}mm": round(float(np.interp(d, depth, F)), 2) for d in (7, 8, 9, 10, 12, 15, 18)
                               if d < depth.max()}
    end = a[t > t[-1] - 0.2]
    out["depth_end_mm"] = round(float(np.median(end[:, 2])), 4)
    if seat_mode:
        out["seat_err_mm"] = round(float(np.median(end[:, 2])) - seat["travel_mm"], 4)
        out["seat_force_end_N"] = round(float(np.median(end[:, 3])), 3)
        out["seated"] = bool(abs(out["seat_err_mm"]) < 0.3)
    else:
        out["reached_stroke"] = bool(out["depth_end_mm"] >= stroke / MM - 0.6)
    return out


# ── USB slot: ContactBench's probe ───────────────────────────────────────────────────────────────────────────────
def usb_insert(variant: str = "f0p4", stick: int = 1, dt: float = 1e-3, backend: str = "cpu",
               mass: float = USB_MASS, gravity: bool = True, verbose: bool = False,
               mech_file: Path | None = None) -> dict:
    """ContactBench's USB probe (module docstring); ``mech_file``: another slot file (a sensitivity study)."""
    gs = init(backend)
    v = cb.variant("usb_slot", variant)
    slug = f"usb_stick_{stick}"
    se = v.entry["info"]["seats"][slug]["approach"]
    seat_s = (v.entry["info"]["top_z"] - v.entry["info"]["seat_tip_z"]) + USB_START_GAP
    sv = cb.variant(slug)
    # the stick's rotational inertia about the slot axis at the probe's mass: conditioning of the angular drive
    m0 = float(sv.entry["bodies"][slug]["mass"])
    R = _quat_to_mat(se["quat_wxyz"])
    I_axis = float(_axis_inertia(sv, slug, R) * mass / m0)
    arm_lin = drive_armature(USB_KP, mass, dt)
    arm_ang = max(0.0, USB_ANG_KP * dt * dt / OMEGA_DT ** 2 - I_axis)
    p_body = np.asarray(se["body_pos"], float)
    tmp = Path(tempfile.mkdtemp(prefix="cb_usb_"))
    xml = probe_xml(sv.file(), tmp / "probe_stick.xml", p_body, se["quat_wxyz"],
                    [{"name": "probe", "type": "slide", "axis": (0.0, 0.0, -1.0), "range": (-0.005, seat_s + 0.003),
                      "armature": arm_lin},
                     {"name": "probe_turn", "type": "hinge", "axis": (0.0, 0.0, -1.0), "range": (-0.5, np.pi + 0.5),
                      "armature": arm_ang, "point": (0.0, 0.0, p_body[2])}], mass=mass)
    scene = make_scene(gs, dt, gravity=gravity)
    slot = scene.add_entity(cb.morph(v) if mech_file is None else gs.morphs.MJCF(file=str(mech_file)))
    probe = scene.add_entity(gs.morphs.MJCF(file=str(xml)))
    scene.build()
    il, ia = _dof(probe, "probe"), _dof(probe, "probe_turn")
    probe.set_dofs_kp([USB_KP, USB_ANG_KP], [il, ia])
    probe.set_dofs_kv([USB_KD, USB_ANG_KD], [il, ia])
    probe.set_dofs_force_range([-USB_EFFORT, -1e3], [USB_EFFORT, 1e3], [il, ia])
    jaws = [_dof(slot, v.joints[j]) for j in ("jaw_right", "jaw_left")]
    st = {"phase": "turn", "t0": 0.0, "s_tgt": 0.0, "a_tgt": 0.0, "F": 0.0, "block": None}
    budget = T_TURN + 0.1 + (0.004 + USB_START_GAP) / USB_SPEED + 0.2 + (0.004 + USB_START_GAP) / (2 * USB_SPEED) + \
        T_TURN + 0.2 + (seat_s + USB_OVERTRAVEL) / USB_SPEED + 0.5
    n = int(round(budget / dt))
    every = max(1, int(round(SAMPLE_S / dt)))
    rows = []
    acc = _Mean(6)
    recent = np.zeros(max(1, int(round(SMOOTH_S / dt))))
    t_wall = time.time()
    for i in range(n):
        t = (i + 1) * dt
        ph = st["phase"]
        if ph == "turn":
            u = min(1.0, t / T_TURN)
            st["a_tgt"] = np.pi * (3 * u * u - 2 * u ** 3)
        elif ph == "flip_in":
            if st["F"] < F_BLOCK:
                st["s_tgt"] = min(st["s_tgt"] + USB_SPEED * dt, USB_START_GAP + 0.004)
        elif ph == "back":
            st["s_tgt"] = max(0.0, st["s_tgt"] - 2 * USB_SPEED * dt)
            if st["s_tgt"] <= 0.0:
                st["a_tgt"] = max(0.0, st["a_tgt"] - np.pi * dt / T_TURN)
        elif ph == "insert":
            st["s_tgt"] = min(st["s_tgt"] + USB_SPEED * dt, seat_s + USB_OVERTRAVEL)
        probe.control_dofs_position([st["s_tgt"], st["a_tgt"]], [il, ia])
        scene.step()
        q = _np(probe.get_dofs_position([il, ia])).reshape(-1)
        s, ang = float(q[0]), float(q[1])
        F_step = float(contact_force(probe)[2])
        recent[i % len(recent)] = F_step
        F = float(recent.mean()) if i + 1 >= len(recent) else float(recent[:i + 1].mean())
        st["F"] = F
        jo = _np(slot.get_dofs_position(jaws)).reshape(-1)
        acc.add([s, F_step, ang, jo[0], jo[1], F_step <= 0.0])
        if (i + 1) % every == 0 or i == n - 1:
            m = acc.pop()
            rows.append((t, USB_PHASES.index(ph), (m[0] - USB_START_GAP) / MM, m[1], m[2], m[3] / MM, m[4] / MM,
                         m[5]))
        el = t - st["t0"]
        if ph == "turn" and t >= T_TURN + 0.1:
            st.update(phase="flip_in", t0=t)
        elif ph == "flip_in" and (F >= F_BLOCK or st["s_tgt"] >= USB_START_GAP + 0.004 - 1e-9):
            st.update(phase="flip_hold", t0=t, block=(s, F))
        elif ph == "flip_hold" and el >= 0.2:
            st["block"] = (max(st["block"][0], s), max(st["block"][1], F))
            st.update(phase="back", t0=t)
        elif ph == "back" and st["s_tgt"] <= 0.0 and st["a_tgt"] <= 0.0 and abs(ang) < 0.01:
            st.update(phase="insert", t0=t)
        elif ph == "insert" and st["s_tgt"] >= seat_s + USB_OVERTRAVEL - 1e-9:
            st.update(phase="hold", t0=t)
        if verbose and i % int(round(0.25 / dt)) == 0:
            print(f"t {t:.2f} {ph} depth {(s - USB_START_GAP) / MM:.3f} F {F:.2f} turn {ang:.3f}", flush=True)
    wall = time.time() - t_wall
    a = np.array(rows)
    out = summarize_usb(a, v, seat_s, st["block"])
    out.update({"variant": v.name, "stick": stick, "dt": dt, "steps": n, "wall_s": round(wall, 1),
                "ms_per_step": round(1e3 * wall / n, 3), "gravity": gravity,
                "drive": {"kp": USB_KP, "kd": USB_KD, "effort": USB_EFFORT, "mass": mass,
                          "armature": round(arm_lin, 6), "omega_dt": round(float(np.sqrt(USB_KP / (mass + arm_lin))
                                                                                  * dt), 3),
                          "ang_kp": USB_ANG_KP, "ang_kd": USB_ANG_KD, "ang_inertia": I_axis,
                          "ang_armature": arm_ang},
                "jaw_conditioning": v.params.get("conditioning"), "reference": REFERENCE["usb_slot"].get(v.name)})
    out["curve"] = a
    return out


USB_CSV = ("t,phase(" + " ".join(f"{i} {p}" for i, p in enumerate(USB_PHASES)) +
           "),tip_depth_mm,force_N,turn_rad,jaw_right_open_mm,jaw_left_open_mm,zero_force_steps")


def _axis_inertia(sv, slug: str, R: np.ndarray) -> float:
    """Rotational inertia of the stick's body about the slot axis (world z) at its file mass, about its COM."""
    root = ET.parse(sv.file()).getroot()
    inert = root.find("worldbody/body/inertial")
    fi = [float(x) for x in inert.get("fullinertia").split()]
    I_b = np.array([[fi[0], fi[3], fi[4]], [fi[3], fi[1], fi[5]], [fi[4], fi[5], fi[2]]])
    I_w = R @ I_b @ R.T
    return float(I_w[2, 2])


def summarize_usb(a: np.ndarray, v, seat_s: float, block) -> dict:
    prm = v.params
    info = v.entry["info"]
    seat_depth = (seat_s - USB_START_GAP) / MM
    ins = a[a[:, 1] == USB_PHASES.index("insert")]
    hold = a[a[:, 1] == USB_PHASES.index("hold")]
    end = hold[-max(1, len(hold) // 3):] if len(hold) else a[-5:]
    depth_end = float(np.median(end[:, 2]))
    jaw_open = [float(np.median(end[:, 5])), float(np.median(end[:, 6]))]
    key_depth = (info["top_z"] - info["key_top_z"]) / MM
    blocked_depth = (block[0] - USB_START_GAP) / MM if block else float("nan")
    blocked_F = block[1] if block else 0.0
    pre_seat = ins[ins[:, 2] < seat_depth - 0.5] if len(ins) else ins
    flat = ins[(ins[:, 2] > 6.0) & (ins[:, 2] < seat_depth - 1.0)] if len(ins) else ins
    ke = float(prm["ke_N_per_m"])
    indent = float(prm["indent_mm"])
    on = np.nonzero(ins[:, 3] > 0.5)[0] if len(ins) else []
    if len(pre_seat):
        F10 = moving_mean(pre_seat[:, 3], max(1, int(round(0.01 / (a[1, 0] - a[0, 0])))))
        peak10, peak10_depth = round(float(F10.max()), 3), round(float(pre_seat[int(np.argmax(F10)), 2]), 3)
    else:
        peak10 = peak10_depth = None
    out = {"seat_tip_depth_mm": round(seat_depth, 3), "tip_depth_end_mm": round(depth_end, 3),
           "peak_10ms_N": peak10, "peak_10ms_depth_mm": peak10_depth,
           "zero_force_step_frac": round(float(flat[:, 7].mean()), 4) if len(flat) else None,
           "seated": bool(abs(depth_end - seat_depth) <= SEAT_TOL / MM),
           "peak_N": round(float(pre_seat[:, 3].max()), 3) if len(pre_seat) else None,
           "peak_depth_mm": round(float(pre_seat[int(np.argmax(pre_seat[:, 3])), 2]), 3) if len(pre_seat) else None,
           "sliding_N": round(float(flat[:, 3].mean()), 3) if len(flat) else None,
           "sliding_std_N": round(float(flat[:, 3].std()), 3) if len(flat) else None,
           "sliding_model_N": round(2 * float(prm["mu"]) * ke * indent * MM, 3),
           "contact_depth_mm": round(float(ins[on[0], 2]), 3) if len(on) else None,
           "jaw_open_seated_mm": [round(x, 4) for x in jaw_open], "indent_mm": indent,
           "jaw_force_seated_N": [round(ke * x * MM, 3) for x in jaw_open],
           "jaw_open_sliding_mm": [round(float(flat[:, 5].mean()), 4), round(float(flat[:, 6].mean()), 4)]
           if len(flat) else None,
           "force_at_depth_N": {f"{d:g}mm": round(float(np.interp(d, ins[:, 2], ins[:, 3])), 2)
                                for d in (1, 2, 4, 6, 8, 10, 11) if len(ins) and d < ins[:, 2].max()},
           "upside_down": {"blocked": bool(blocked_F >= 0.9 * F_BLOCK and blocked_depth <= key_depth + 0.5),
                           "tip_depth_mm": round(blocked_depth, 3), "key_top_depth_mm": round(key_depth, 3),
                           "force_N": round(blocked_F, 3), "force_cap_N": F_BLOCK},
           "finite": bool(np.isfinite(a).all())}
    out["pass"] = bool(out["finite"] and out["seated"] and out["upside_down"]["blocked"] and (out["peak_N"] or 0) < 150)
    return out


# ── free plugs: where the springs close on a free plug, and what holds it ────────────────────────────────────────
def _condition_free(ent, mass: float | None, armature: float | None) -> dict:
    """Conditioning of a free body for its contacts: ``mass`` (``entity.set_mass``: mass and inertia scaled, and with
    them the contact weights that set the contact stiffness, fact 6 of the port brief) or ``armature`` on its free
    joint's translation (inertia without weight; Genesis recomputes the weights itself)."""
    m0 = float(ent.get_mass())
    rec = {"mass_file_kg": m0}
    if mass is not None:
        ent.set_mass(mass)
        rec["mass_kg"] = mass
    if armature is not None:
        dofs = ent.joints[0].dofs_idx_local[:3]
        ent.set_dofs_armature([armature] * 3, dofs)
        rec["translational_armature_kg"] = armature
    rec["invweight"] = [round(float(x), 4) for x in _np(ent.get_links_invweight()).reshape(-1)]
    return rec


def _hold(kind: str, variant: str, plug: int, dt: float, mass, armature, backend: str, settle: float,
          pull_rate: float) -> dict:
    gs = init(backend)
    asset = "outlet" if kind == "outlet" else "usb_slot"
    v = cb.variant(asset, variant)
    info = v.entry["info"]
    if kind == "outlet":
        slug = f"charging_block_{plug}"
        s = info["seats"][slug]
        pos, quat = s["body_pos_seat"], s["quat_wxyz"]
        joints = ("pad_wide", "pad_narrow")
        axis_xy = np.mean([info["slots"][j]["center"] for j in joints], axis=0)     # the pads' resultant
    else:
        slug = f"usb_stick_{plug}"
        s = info["seats"][slug]["seat"]
        pos, quat = s["body_pos"], s["quat_wxyz"]
        joints = ("jaw_right", "jaw_left")
        axis_xy = np.zeros(2)                                                       # the slot axis
    prm = v.params
    indent = float(prm["indent_mm"])
    ke = float(prm["ke_N_per_m"])
    hold_ref = 2.0 * float(prm["mu"]) * ke * indent * MM
    scene = make_scene(gs, dt, gravity=True)
    mech = scene.add_entity(cb.morph(v))
    free = scene.add_entity(cb.morph(cb.variant(slug), pos=tuple(pos), quat=tuple(quat)))
    scene.build()
    cond = _condition_free(free, mass, armature)
    idx = [_dof(mech, v.joints[j]) for j in joints]
    # the springs start where they touch the plug (opened by the indent), at rest: the contacts take the load
    mech.set_dofs_position([indent * MM] * 2, idx)
    m_now = float(free.get_mass())
    link = free.base_link.idx
    rate = pull_rate * hold_ref                    # N/s: the model's holding force after 1 / pull_rate s
    n_s = int(round(settle / dt))
    n_max = n_s + int(round(2.5 / pull_rate / dt))
    every = max(1, int(round(SAMPLE_S / dt)))
    acc = _Mean(6)
    rows = []
    z0 = None
    breakaway = None
    i_end = n_max
    t0 = time.time()
    i = 0
    while i < i_end:
        t = (i + 1) * dt
        F = 0.0 if i < n_s or breakaway is not None else rate * (i - n_s + 1) * dt    # released at breakaway
        if F > 0.0:
            # a pull along +z through the springs' resultant line: the force at the COM and its moment about it
            com = _np(free.get_links_pos(ref="link_com")).reshape(-1)
            arm_xy = axis_xy - com[:2]
            free._solver.apply_links_external_force(np.array([[0.0, 0.0, F]]), [link], ref="link_com")
            free._solver.apply_links_external_torque(np.array([[arm_xy[1] * F, -arm_xy[0] * F, 0.0]]), [link],
                                                     ref="link_com")
        scene.step()
        p = _np(free.get_pos()).reshape(-1)
        q = _np(mech.get_dofs_position(idx)).reshape(-1)
        if i == n_s - 1:
            z0 = float(p[2])
        acc.add([F, p[0] - pos[0], p[1] - pos[1], p[2] - pos[2], q[0], q[1]])
        if (i + 1) % every == 0 or i == i_end - 1:
            m = acc.pop()
            rows.append((t, m[0], *(m[1:6] / MM)))
        if z0 is not None and breakaway is None and i >= n_s and p[2] - z0 > 0.3 * MM:
            breakaway = F
            i_end = min(n_max, i + int(round(0.02 / dt)))
        i += 1
    wall = time.time() - t0
    a = np.array(rows)
    t = a[:, 0]
    rest = a[(t > settle - 0.15) & (t <= settle)]
    z_set = float(rest[:, 4].mean())

    def rise_at(frac):
        k = np.nonzero(a[:, 1] >= frac * hold_ref)[0]
        return None if not len(k) else round(float(a[k[0], 4] - z_set), 4)

    out = {"kind": kind, "variant": v.name, "plug": slug, "dt": dt, "conditioning": cond, "mass_kg": m_now,
           "indent_mm": indent, "ke": ke, "pull_rate_N_per_s": round(rate, 3),
           "pull_axis_xy_mm": [round(float(x), 4) for x in axis_xy / MM],
           "open_mm": [round(float(rest[:, 5].mean()), 4), round(float(rest[:, 6].mean()), 4)],
           "seat_offset_mm": [round(float(x), 4) for x in rest[:, 2:5].mean(axis=0)],
           "hold_model_N": round(hold_ref, 3), "weight_N": round(m_now * 9.81, 4),
           "breakaway_N": None if breakaway is None else round(float(breakaway - m_now * 9.81), 3),
           "rise_at_50pct_model_mm": rise_at(0.5), "rise_at_90pct_model_mm": rise_at(0.9),
           "ms_per_step": round(1e3 * wall / max(1, i), 3), "finite": bool(np.isfinite(a).all())}
    out["open_over_indent"] = [round(x / indent, 4) for x in out["open_mm"]]
    out["sink_mm"] = [round(indent - x, 4) for x in out["open_mm"]]
    if breakaway is not None:
        out["breakaway_err"] = round(out["breakaway_N"] / hold_ref - 1.0, 4)
        out["breakaway_from_open_N"] = round(float(prm["mu"]) * ke * MM * sum(out["open_mm"]), 3)
    out["curve"] = a
    return out


HOLD_CSV = "t,pull_N,dx_mm,dy_mm,dz_mm,spring_a_open_mm,spring_b_open_mm"


def outlet_hold(variant: str = "f0p85", block: int = 3, dt: float = 1e-3, mass: float | None = None,
                armature: float | None = None, backend: str = "cpu", settle: float = 0.6,
                pull_rate: float = 2.0) -> dict:
    """A free block settled in its seat, then pulled out along the slots (``pull_rate`` x the model's holding force
    per second, through the pads' resultant line)."""
    return _hold("outlet", variant, block, dt, mass, armature, backend, settle, pull_rate)


def usb_hold(variant: str = "f0p4", stick: int = 1, dt: float = 1e-3, mass: float | None = None,
             armature: float | None = None, backend: str = "cpu", settle: float = 0.6, pull_rate: float = 2.0) -> dict:
    """A free stick settled in its seat, then pulled out along the slot axis (as :func:`outlet_hold`)."""
    return _hold("usb", variant, stick, dt, mass, armature, backend, settle, pull_rate)


# ── output ───────────────────────────────────────────────────────────────────────────────────────────────────────
CSV_HEADERS = {"pad_law": "t,force_N,pad_wide_mm,pad_narrow_mm", "jaw_law": "t,force_N,jaw_right_mm,jaw_left_mm",
               "outlet_insert": OUTLET_CSV, "usb_insert": USB_CSV, "outlet_hold": HOLD_CSV, "usb_hold": HOLD_CSV}


def write(res: dict, probe: str, name: str, out: Path = OUT) -> Path:
    d = out / probe
    d.mkdir(parents=True, exist_ok=True)
    curve = res.pop("curve", None)
    if curve is not None:
        np.savetxt(d / f"{name}.csv", curve, delimiter=",", header=CSV_HEADERS[probe], comments="", fmt="%.6g")
    (d / f"{name}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    return d / f"{name}.json"


def run_name(probe: str, a) -> str:
    dt = f"dt{a.dt * 1e3:g}ms"
    if probe in ("pad_law", "jaw_law"):
        return f"{a.variant}_{dt}"
    if probe == "outlet_insert":
        return f"{a.variant}_block{a.block}{'_seat' if a.seat else ''}_{dt}"
    if probe == "usb_insert":
        return f"{a.variant}_stick{a.stick}_{dt}"
    tag = (f"_m{a.mass * 1e3:g}g" if a.mass is not None else "") + \
          (f"_arm{a.armature * 1e3:g}g" if a.armature is not None else "")
    plug = a.block if probe == "outlet_hold" else a.stick
    return f"{a.variant}_{'block' if probe == 'outlet_hold' else 'stick'}{plug}{tag}_{dt}"


# ── sweep: every probe at every dt, in subprocesses, and the comparison table ────────────────────────────────────
def sweep_jobs(dts) -> list[list[str]]:
    jobs = []
    for dt in dts:
        d = ["--dt", f"{dt:g}"]
        for v in OUTLET_VARIANTS:
            jobs.append(["pad_law", "--variant", v, *d])
            for b in INSERT_BLOCKS:
                jobs.append(["outlet_insert", "--variant", v, "--block", str(b), *d])
        for b in (1, 2, 3, 4, 5):
            jobs.append(["outlet_insert", "--variant", "f0p85", "--block", str(b), "--seat", *d])
        for v in USB_VARIANTS:
            jobs.append(["jaw_law", "--variant", v, *d])
            jobs.append(["usb_insert", "--variant", v, "--stick", "1", *d])
        for s in (2, 3, 4):
            jobs.append(["usb_insert", "--variant", "f0p4", "--stick", str(s), *d])
    for dt in dts:
        d = ["--dt", f"{dt:g}"]
        for extra in ([], ["--mass", "0.06"]):
            for v in ("f0p4", "f0p85"):
                for b in INSERT_BLOCKS:
                    jobs.append(["outlet_hold", "--variant", v, "--block", str(b), *extra, *d])
        for extra in ([], ["--mass", "0.015"], ["--mass", "0.06"]):
            for v in ("f0p2", "f0p6"):
                jobs.append(["usb_hold", "--variant", v, "--stick", "1", *extra, *d])
    jobs.append(["outlet_hold", "--variant", "f0p85", "--block", "3", "--armature", "0.06", "--dt", "0.001"])
    jobs.append(["usb_hold", "--variant", "f0p2", "--stick", "1", "--armature", "0.015", "--dt", "0.001"])
    return jobs


def sweep(dts, jobs: int = 16, out: Path = OUT) -> None:
    todo = sweep_jobs(dts)
    running: list[tuple[subprocess.Popen, list[str]]] = []
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    k = 0
    while todo or running:
        while todo and len(running) < jobs:
            args = todo.pop(0)
            log = open(logs / f"job_{k:03d}.log", "w")
            k += 1
            p = subprocess.Popen([sys.executable, "-m", "scripts.assets.contactbench.probes_insertion", *args],
                                 cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
            running.append((p, args))
        time.sleep(2.0)
        for p, args in list(running):
            if p.poll() is not None:
                running.remove((p, args))
                print(("ok   " if p.returncode == 0 else "FAIL ") + " ".join(args), flush=True)
    table(out)


def _load(out: Path, probe: str) -> list[dict]:
    d = out / probe
    return [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))] if d.exists() else []


def _dev(x, ref):
    return None if x is None or ref in (None, 0) else round(100.0 * (x / ref - 1.0), 1)


def table(out: Path = OUT) -> list[dict]:
    """Every validation number against its reference (``out/table.json``, ``out/table.md``)."""
    rows = []

    def add(group, what, dt, val, ref, src, tol=None):
        rows.append({"group": group, "what": what, "dt_ms": None if dt is None else round(dt * 1e3, 3),
                     "value": val, "reference": ref, "dev_pct": _dev(val, ref) if isinstance(val, (int, float)) and
                     isinstance(ref, (int, float)) else None, "source": src, "tol_pct": tol})

    for probe, grp, joints, stop, src in (("pad_law", "outlet pad law", ("pad_wide", "pad_narrow"), 3.0,
                                            "ContactBench outlet.py"),
                                           ("jaw_law", "usb jaw law", ("jaw_right", "jaw_left"), 1.2,
                                            "ContactBench usb_slot.py")):
        for r in _load(out, probe):
            for j in joints:
                add(grp, f"{r['variant']} {j} rate [N/m]", r["dt"], r[j]["ke_fit"], r["ke"], src + " ke", 2)
                add(grp, f"{r['variant']} {j} position at the stop, pushed 17-25 % past it [mm]", r["dt"],
                    r[j]["q_max_mm"], stop, src + " travel", 3)
                add(grp, f"{r['variant']} {j} rest after the ramp [mm]", r["dt"], r[j]["q_rest_end_mm"], 0.0,
                    src + " (rest on the lower limit / at 0)", None)
            rel = r["release"]
            add(grp, f"{r['variant']} release from {rel['from_mm']:g} mm: rms error / start (omega "
                f"{rel['omega_rad_s']:g} rad/s, zeta {rel['zeta']:g})", r["dt"], rel["rms_err_over_from"], 0.0,
                "the conditioned spring-mass-damper, exact", None)
    for r in _load(out, "outlet_insert"):
        ref = REFERENCE["outlet"].get(r["variant"], {})
        tag = f"{r['variant']} block {r['block']}"
        if r.get("seat_mode"):
            add("outlet seat", f"{tag} stop depth, 80 N clamp [mm]", r["dt"], r.get("depth_end_mm"),
                r["travel_to_seat_mm"], "CAD seat (outlet.block_seats)", None)
            continue
        add("outlet insert", f"{tag} plateau [N]", r["dt"], r.get("plateau_N"), r.get("plateau_ref_N"),
            "ContactBench model 2 mu ke indent", 10)
        add("outlet insert", f"{tag} plateau [N]", r["dt"], r.get("plateau_N"), ref.get("plateau_fig_N"),
            "ContactBench probe traces (README figure)", 10)
        if ref.get("paper_printed_N"):
            add("outlet insert", f"{tag} plateau [N]", r["dt"], r.get("plateau_N"), ref["paper_printed_N"],
                "paper Fig. 5(c), printed outlet", None)
        add("outlet insert", f"{tag} entry peak, 10 ms mean [N]", r["dt"], r.get("peak_10ms_N"),
            ref.get("peak_fig_N"), "ContactBench probe traces (README figure)", None)
        add("outlet insert", f"{tag} entry peak, 1 ms mean [N]", r["dt"], r.get("peak_N"), ref.get("peak_fig_N"),
            "ContactBench probe traces (README figure)", None)
        add("outlet insert", f"{tag} first contact depth [mm]", r["dt"], r.get("contact_depth_mm"),
            REFERENCE["outlet"]["contact_depth_fig_mm"], "ContactBench probe traces (README figure)", None)
        add("outlet insert", f"{tag} pad opening / indent on the plateau", r["dt"],
            None if "pad_open_over_indent" not in r else float(np.mean(r["pad_open_over_indent"])), 1.0,
            "ContactBench model", None)
        add("outlet insert", f"{tag} steps without contact force on the plateau [fraction]", r["dt"],
            r.get("zero_force_step_frac"), 0.0, "(Genesis chatter)", None)
    for r in _load(out, "usb_insert"):
        ref = REFERENCE["usb_slot"].get(r["variant"], {})
        tag = f"{r['variant']} stick {r['stick']}"
        add("usb insert", f"{tag} sliding [N]", r["dt"], r.get("sliding_N"), ref.get("sliding_N"),
            "usb_slot.py MEASURED (stick 1)", 10)
        add("usb insert", f"{tag} sliding [N]", r["dt"], r.get("sliding_N"), r.get("sliding_model_N"),
            "model 2 mu ke indent", 10)
        add("usb insert", f"{tag} peak, 10 ms mean [N]", r["dt"], r.get("peak_10ms_N"), ref.get("peak_N"),
            "usb_slot.py MEASURED (stick 1)", None)
        add("usb insert", f"{tag} peak, 1 ms mean [N]", r["dt"], r.get("peak_N"), ref.get("peak_N"),
            "usb_slot.py MEASURED (stick 1)", None)
        add("usb insert", f"{tag} jaw opening seated [mm]", r["dt"], float(np.mean(r["jaw_open_seated_mm"])),
            ref.get("jaw_open_mm"), "usb_slot.py MEASURED (stick 1)", 10)
        add("usb insert", f"{tag} upside down: stop depth at the 15 N cap [mm]", r["dt"],
            r["upside_down"]["tip_depth_mm"], REFERENCE["usb_slot"]["blocked_depth_mm"], "usb_slot.py MEASURED", 10)
        add("usb insert", f"{tag} seated tip depth [mm]", r["dt"], r["tip_depth_end_mm"],
            REFERENCE["usb_slot"]["seat_depth_mm"], "CAD seat (seat within 0.3 mm)", None)
        add("usb insert", f"{tag} steps without contact force while sliding [fraction]", r["dt"],
            r.get("zero_force_step_frac"), 0.0, "(Genesis chatter)", None)
    for probe in ("outlet_hold", "usb_hold"):
        for r in _load(out, probe):
            c = r["conditioning"]
            tag = f"{r['variant']} {r['plug']} " + (f"mass {c['mass_kg'] * 1e3:g} g" if "mass_kg" in c else
                                                     f"armature {c['translational_armature_kg'] * 1e3:g} g"
                                                     if "translational_armature_kg" in c else
                                                     f"file mass {c['mass_file_kg'] * 1e3:.3g} g")
            add(probe.replace("_", " "), f"{tag}: spring opening / indent, settled", r["dt"],
                float(np.mean(r["open_over_indent"])), 1.0, "ContactBench model", None)
            add(probe.replace("_", " "), f"{tag}: pull-out force (rise 0.3 mm), weight removed [N]", r["dt"],
                r.get("breakaway_N"), r["hold_model_N"], "model 2 mu ke indent", None)
    (out / "table.json").write_text(json.dumps(rows, indent=1) + "\n")
    lines = ["| group | quantity | dt [ms] | value | reference | dev [%] | reference source |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        v = r["value"]
        lines.append(f"| {r['group']} | {r['what']} | {r['dt_ms']} | {v if v is None else round(v, 4)} | "
                     f"{r['reference']} | {r['dev_pct']} | {r['source']} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", choices=["pad_law", "jaw_law", "outlet_insert", "usb_insert", "outlet_hold", "usb_hold",
                                      "sweep", "table"])
    ap.add_argument("--variant", default=None)
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--stick", type=int, default=1)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--dts", type=float, nargs="*", default=[5e-4, 1e-3, 2e-3])
    ap.add_argument("--seat", action="store_true", help="outlet_insert: on to the seat with a force clamp")
    ap.add_argument("--mass", type=float, default=None, help="hold probes: the free plug's mass [kg]")
    ap.add_argument("--armature", type=float, default=None, help="hold probes: translational armature [kg]")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    if a.probe == "sweep":
        sweep(a.dts, a.jobs, a.out)
        return
    if a.probe == "table":
        for r in table(a.out):
            print(r)
        return
    if a.variant is None:
        a.variant = "f0p85" if a.probe in ("pad_law", "outlet_insert", "outlet_hold") else "f0p4"
    if a.probe == "pad_law":
        res = pad_law(a.variant, a.dt, a.backend)
    elif a.probe == "jaw_law":
        res = jaw_law(a.variant, a.dt, a.backend)
    elif a.probe == "outlet_insert":
        res = outlet_insert(a.variant, a.block, a.dt, a.backend, seat=a.seat, verbose=a.verbose)
    elif a.probe == "usb_insert":
        res = usb_insert(a.variant, a.stick, a.dt, a.backend, verbose=a.verbose)
    elif a.probe == "outlet_hold":
        res = outlet_hold(a.variant, a.block, a.dt, a.mass, a.armature, a.backend)
    else:
        res = usb_hold(a.variant, a.stick, a.dt, a.mass, a.armature, a.backend)
    path = write(res, a.probe, run_name(a.probe, a), a.out)
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}, indent=1, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main()
