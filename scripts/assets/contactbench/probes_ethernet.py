"""Probes of the Ethernet plug and slot (``ethernet_plug_and_slot``) in Genesis 0.4.3, after ContactBench's
``force_bench.kit.mechanisms.ethernet`` (its ``run_probe`` and docstring, the reference numbers).

    python -m scripts.assets.contactbench.probes_ethernet insert --dt 1e-3     # ContactBench's probe sequence
    python -m scripts.assets.contactbench.probes_ethernet tab_law --dt 2e-3    # the hinge without contact
    python -m scripts.assets.contactbench.probes_ethernet settle --dt 2e-3     # a free plug left in port 3
    python -m scripts.assets.contactbench.probes_ethernet check --dt 1e-3      # load + settle of each role
    python -m scripts.assets.contactbench.probes_ethernet kinematics           # latch kinematics on the hulls
    python -m scripts.assets.contactbench.probes_ethernet sweep --dts 5e-4 1e-3 2e-3   # all of it, a table

insert   a plug on a prismatic probe joint (the plug file with its free joint replaced) in front of port 1, nose 2 mm
         out of the mouth, a free plug seated in port 3 (gravity on, as ContactBench's kit check): driven in at
         5 mm/s by a stiff PD (2e5 N/m, 300 N.s/m, 80 N clamp; 3000 N.s/m while it strokes: DRIVE_KV_STROKE),
         pulled with 10 N, then up to 30 N, let back, its tab pressed by a 0.32 N.m hinge torque, pulled with 10 N,
         un-pressed over 0.3 s, driven back in.  The force is the contact force on the probe plug (body + tab) along
         the port axis, positive resisting insertion, averaged over ContactBench's 1/60 s frames (``frames``).
tab_law  the probe plug alone, held: a hinge torque ramped 0 -> 0.32 N.m -> 0 (stiffness, stop), then a release from
         10 deg (natural frequency, damping ratio: the conditioning).
settle   the slot and a free plug seated in port 3, tab at its seat angle (4.99 deg), gravity: where it comes to rest.
check    each role as ``check.py`` checks it (the plug dropped on a plane, a cube dropped on the slot) and the
         mechanism (the settle), since ``check.py`` loads a mechanism as one file.

CPU backend; CSV + JSON to outputs/contactbench/probes/ethernet/ (under the repo) by default.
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
from scripts.assets.contactbench.mechanisms import ethernet as E  # noqa: E402
from scripts.assets.contactbench.probes import init, make_scene  # noqa: E402

ASSET = "ethernet_plug_and_slot"
OUT = REPO / "outputs" / "contactbench" / "probes" / "ethernet"
CB_CSV = OUT / "cbref" / "ethernet-plug-and-slot" / "default" / "probe_force.csv"

# ── ContactBench's probe protocol (force_bench.kit.mechanisms.ethernet) ──────────────────────────────────────────
PROBE_PORT = 1
PROBE_START_GAP = 0.002     # m, nose out of the mouth at the start
SPEED = 0.005               # m/s, insertion
OVERTRAVEL = 0.0004         # m, insertion target past the seat (the drive's clamp bounds the push)
F_LIGHT, F_STRONG = 10.0, 30.0
LIGHT_RISE_MAX = 0.0015     # m
PRESS_TORQUE = 0.32         # N.m on the hinge (the spring at the stop: 0.25 N.m)
PRESS_LEVER = 0.0137        # m, hinge -> the tab's top face at the mouth when seated (N <-> N.m)
EXTRACT_MIN = 0.005
SEAT_TOL = 0.0003
PEAK_MAX = 150.0
T_UNPRESS = 0.3
DRIVE_KP, DRIVE_KV, DRIVE_EFFORT = 2.0e5, 300.0, 80.0       # ContactBench's probe drive
#: N.s/m, the drive's damping while it strokes the plug in (insert, reinsert).  In Genesis the tab-lip contact drops
#: out for a step now and then (pyramidal friction cone: a sliding contact lifts off), and ContactBench's 300 lets the
#: drive's stored force (~15 N) throw the plug ~50 um forward each time: a stick-slip that loses part of the stroke's
#: work.  3000 (kv / kp = 15 ms, quasi-static at 5 mm/s) limits a release to ~5 um.  Pulls and holds keep 300.
DRIVE_KV_STROKE = 3000.0
FRAME_HZ = 60.0             # ContactBench's probe rows: one per frame (dt 1/1920 s, 32 substeps)
#: m the probe plug rides above the floor.  The prismatic probe holds the plug's height, and the collision hulls'
#: 1 um crop offsets put its nose 1-2 um into the floor's hull at the CAD height: a stiff contact under a rigid
#: joint (tens of N, friction that stalls the drive).  5 um clears it (ContactBench's contact margin, 0.15 mm, does
#: the opposite: the floor pushes on the held plug, its 0.67 N "sliding" force)
Z_CLEAR = 5e-6
SEATED_PORT = 3
PHASES = ("insert", "hold", "light_pull", "strong_pull", "reseat", "press", "pressed_pull", "unpress", "reinsert",
          "done")
SEAT_DEPTH_MM = (E.MOUTH_Y - E.BACK_WALL_Y) * 1e3             # 15.0: nose depth below the mouth when seated
CSV_HEADER = ("t,phase(" + " ".join(f"{i} {p}" for i, p in enumerate(PHASES)) + "),nose_depth_mm,slot_force_out_N,"
              "tab_deg,pull_cmd_N,press_cmd_N_m")

#: ContactBench's numbers: docstring ("Measured: ...") and its kit-check report (contactbench-sim f51f6aa,
#: ``force-bench kit check ethernet-plug-and-slot``, rerun here: identical); min / snap / contact from its CSV
REFERENCE = {
    "sliding_N": 0.67, "peak_N": 14.05, "peak_at_depth_mm": 7.26, "min_N": -19.25, "min_at_depth_mm": 14.09,
    "contact_at_depth_mm": 5.1, "tab_max_deg": 14.79, "snap_mm_before_seat": 0.86, "tab_seated_deg": 4.95,
    "depth_seated_mm": 15.013, "light_rise_mm": 0.926, "strong_held_N": 30.0, "strong_rise_mm": 0.97,
    "press_tab_deg": 19.99, "pressed_extracted_mm": 8.14, "pressed_resistance_N": 2.83, "reinsert_tab_max_deg": 14.79,
    "reinsert_tab_deg": 4.95, "reinsert_depth_mm": 15.013, "seated_backed_off_mm": 0.771, "seated_tab_deg": 3.5,
    "force_at_depth_N": {"2mm": 0.67, "4mm": 0.67, "6mm": 11.6, "8mm": 13.13, "10mm": 12.28, "11mm": 11.63,
                         "12mm": 9.23, "13mm": 7.82, "14mm": -12.87, "14.5mm": 3.88},
}
#: the latch kinematics of ContactBench's docstring (exact CAD sections)
REFERENCE_KINEMATICS = {"first_contact_mm_from_seat": 9.9, "max_deg": 15.2, "snap_at_mm_from_seat": 0.85,
                        "seat_deg": 4.99, "stop_deg": 19.82, "withdrawal_play_mm": 0.85, "tab_deg_at_play": 3.9}


# ── scene pieces ─────────────────────────────────────────────────────────────────────────────────────────────────
def probe_plug_xml(path: Path, port: int = PROBE_PORT, lift: float | None = None, travel=(-0.005, None),
                   z_clear: float = 0.0) -> tuple[Path, np.ndarray]:
    """The plug file with its free joint replaced by the prismatic probe joint ``probe`` along -y (the insertion),
    the body at ``port``'s seat withdrawn by ``lift`` (default: the nose PROBE_START_GAP out of the mouth) and raised
    by ``z_clear``.  Returns the file and the body's start position (slot frame)."""
    v = cb.variant(ASSET)
    lift = (E.MOUTH_Y - E.BACK_WALL_Y) + PROBE_START_GAP if lift is None else float(lift)
    p0 = E.seat_pos(port, lift) + np.array([0.0, 0.0, z_clear])
    root = ET.parse(v.file("plug")).getroot()
    root.find("compiler").set("meshdir", str(v.file("plug").parent / "meshes"))
    body = root.find("worldbody/body")
    body.set("pos", " ".join(f"{x:.9g}" for x in p0))
    fj = body.find("freejoint")
    body.remove(fj)
    hi = lift + 0.003 if travel[1] is None else travel[1]
    # armature 0 explicitly: Genesis's MJCF loader gives a joint without one ``default_armature`` = 0.1 kg
    body.insert(0, ET.Element("joint", name="probe", type="slide", axis="0 -1 0", range=f"{travel[0]:g} {hi:g}",
                              armature="0"))
    path.write_text(ET.tostring(root, encoding="unicode"))
    return path, p0


def _tmpdir() -> Path:
    """A scratch directory for the probe's MJCF files (under OUT when it exists, else the system's temp)."""
    root = OUT / "tmp" if OUT.exists() else None
    if root is not None:
        root.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="cb_ethernet_", dir=root))


def _tab_dof(ent) -> int:
    return ent.get_joint("tab").dofs_idx_local[0]


def _np(x) -> np.ndarray:
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def latch_geoms(ent, file: Path) -> list:
    """The Genesis geoms of ``ent`` (loaded from ``file``) that carry the latch solref (``E.latch_solref``)."""
    root = ET.parse(file).getroot()
    names = [g.get("name") for g in root.iter("geom") if g.get("group") == "3"]
    return [g for n, g in zip(names, ent.geoms) if (n.startswith("tab_") or n.split("_", 1)[-1]
                                                     in E.LATCH_INSERT_PIECES)]


def set_latch_dampratio(pairs, zeta: float) -> None:
    """Override the latch geoms' damping ratio at run time (sensitivity of the probe to LATCH_DAMPRATIO)."""
    for ent, file in pairs:
        for g in latch_geoms(ent, file):
            sp = _np(g.sol_params).copy()
            sp[1] = zeta
            g.set_sol_params(sp)


def contact_force_out(ent) -> float:
    """Contact force on all links of ``ent`` along the port axis (+y: out of the ports)."""
    f = _np(ent.get_links_net_contact_force()).reshape(-1, 3)
    return float(f[:, 1].sum())


# ── insert: ContactBench's probe sequence ────────────────────────────────────────────────────────────────────────
def insert(dt: float = 1e-3, backend: str = "cpu", seated: bool = True, z_clear: float = Z_CLEAR, gravity: bool = True,
           record_every: int | None = None, kp: float = DRIVE_KP, kv: float = DRIVE_KV,
           kv_stroke: float = DRIVE_KV_STROKE, latch_zeta: float | None = None, verbose: bool = False) -> dict:
    """ContactBench's probe sequence; the summary is on the force averaged over ContactBench's frames (1/60 s; the
    instantaneous numbers under ``instantaneous``), rows (``curve``) every ~1 ms.  ``latch_zeta`` overrides the
    latch geoms' damping ratio (the asset's: ``E.LATCH_DAMPRATIO``)."""
    gs = init(backend)
    v = cb.variant(ASSET)
    tmp = _tmpdir()
    xml, p0 = probe_plug_xml(tmp / "probe_plug.xml", z_clear=z_clear)
    seat_s = (E.MOUTH_Y - E.BACK_WALL_Y) + PROBE_START_GAP           # probe travel from the start to the seat
    scene = make_scene(gs, dt, gravity=gravity)
    slot = scene.add_entity(cb.morph(v, "slot"))
    probe = scene.add_entity(gs.morphs.MJCF(file=str(xml)))
    free = scene.add_entity(cb.morph(v, "plug", pos=tuple(E.seat_pos(SEATED_PORT)))) if seated else None
    scene.build()
    if latch_zeta is not None:
        set_latch_dampratio([(slot, v.file("slot")), (probe, xml)] + ([(free, v.file("plug"))] if free else []),
                            latch_zeta)
    pdof, tdof = probe.get_joint("probe").dofs_idx_local[0], _tab_dof(probe)
    probe.set_dofs_kp(np.array([kp]), [pdof])

    def set_kv(phase):
        probe.set_dofs_kv(np.array([kv_stroke if phase in ("insert", "reinsert") else kv]), [pdof])
    set_kv("insert")
    probe.set_dofs_force_range(np.array([-DRIVE_EFFORT]), np.array([DRIVE_EFFORT]), [pdof])
    if free is not None:
        free.set_dofs_position(np.array([E.SEAT_TAB_RAD]), [_tab_dof(free)])
    st = {"phase": "insert", "t0": 0.0, "s_tgt": 0.0, "press": 0.0, "pull": 0.0, "seat_s": seat_s, "s_hold": 0.0}
    budget = 0.1 + (seat_s + OVERTRAVEL) / SPEED + 0.4 + 0.7 + 0.8 + 0.5 + 0.6 + 1.2 + T_UNPRESS + 0.1 + 0.2 + \
        0.010 / SPEED + 0.4
    n = int(round(budget / dt))
    every = record_every or max(1, int(round(1e-3 / dt)))
    rows = []
    t_wall = time.time()
    for i in range(n):
        q = _np(probe.get_dofs_position([pdof]))
        s = float(q.reshape(-1)[0])
        ph = st["phase"]
        if ph in ("insert", "reinsert"):
            st["s_tgt"] = min(st["s_tgt"] + SPEED * dt, seat_s + OVERTRAVEL)
        elif ph in ("hold", "reseat", "press", "done"):
            st["s_tgt"] = seat_s + OVERTRAVEL * 0.5
        elif ph in ("light_pull", "strong_pull", "pressed_pull"):
            st["s_tgt"] = s - st["pull"] / kp                      # a constant-force pull through the position drive
        elif ph == "unpress":
            st["s_tgt"] = st["s_hold"]
        probe.control_dofs_position(np.array([st["s_tgt"]]), [pdof])
        probe.control_dofs_force(np.array([st["press"]]), [tdof])
        scene.step()
        t = (i + 1) * dt
        qq = _np(probe.get_dofs_position([pdof, tdof])).reshape(-1)
        s, ang = float(qq[0]), float(qq[1])
        F = contact_force_out(probe)
        if i % every == 0 or i == n - 1:
            rows.append((t, PHASES.index(ph), (s - (seat_s - SEAT_DEPTH_MM * 1e-3)) * 1e3, F, float(np.degrees(ang)),
                         st["pull"], st["press"]))
        el = t - st["t0"]
        if ph == "insert" and st["s_tgt"] >= seat_s + OVERTRAVEL - 1e-9 and el > 0.1:
            st.update(phase="hold", t0=t)
        elif ph == "hold" and el >= 0.4:
            st.update(phase="light_pull", t0=t, seat_s_meas=s)
        elif ph == "light_pull":
            st["pull"] = F_LIGHT * min(1.0, el / 0.2)
            if el >= 0.7:
                st.update(phase="strong_pull", t0=t)
        elif ph == "strong_pull":
            st["pull"] = F_LIGHT + (F_STRONG - F_LIGHT) * min(1.0, el / 0.6)
            if el >= 0.8 or s < st["seat_s_meas"] - 0.004:
                st.update(phase="reseat", t0=t, pull=0.0)
        elif ph == "reseat" and el >= 0.5:
            st.update(phase="press", t0=t)
        elif ph == "press":
            st["press"] = PRESS_TORQUE * min(1.0, el / 0.4)
            if el >= 0.6:
                st.update(phase="pressed_pull", t0=t)
        elif ph == "pressed_pull":
            st["pull"] = F_LIGHT * min(1.0, el / 0.2)
            if el >= 1.2 or s < st["seat_s_meas"] - 0.008:
                st.update(phase="unpress", t0=t, pull=0.0, s_hold=s)
        elif ph == "unpress":
            st["press"] = PRESS_TORQUE * max(0.0, 1.0 - el / T_UNPRESS)
            if el >= T_UNPRESS + 0.1:
                st.update(phase="reinsert", t0=t, press=0.0, s_tgt=s)
        elif ph == "reinsert" and st["s_tgt"] >= seat_s + OVERTRAVEL - 1e-9 and el > 0.1:
            st.update(phase="done", t0=t)
        if st["phase"] != ph:
            set_kv(st["phase"])
        if verbose and i % int(round(0.5 / dt)) == 0:
            print(f"t {t:.2f} {ph} depth {rows[-1][2]:.3f} F {F:.2f} tab {np.degrees(ang):.2f}", flush=True)
    wall = time.time() - t_wall
    a = np.array(rows)
    out = summarize(frames(a))
    inst = summarize(a)
    ins = a[(a[:, 1] == PHASES.index("insert")) & (a[:, 2] > 6.0) & (a[:, 2] < 12.0)]
    out["instantaneous"] = {k: inst[k] for k in ("peak_N", "min_N", "force_at_depth_N", "pass")}
    out["instantaneous"]["zero_force_fraction_6_12mm"] = round(float(np.mean(np.abs(ins[:, 3]) < 0.05)), 4) \
        if len(ins) else None
    out.update({"dt": dt, "steps": n, "wall_s": round(wall, 1), "ms_per_step": round(1e3 * wall / n, 3),
                "z_clear_um": z_clear * 1e6, "gravity": gravity,
                "drive": {"kp": kp, "kv": kv, "kv_stroke": kv_stroke, "effort": DRIVE_EFFORT},
                "invweight": {"probe_plug": _np(probe.get_link("plug").invweight).tolist(),
                              "probe_tab": _np(probe.get_link("plug_tab").invweight).tolist()}})
    if free is not None:
        pos = _np(free.get_pos()).reshape(-1)
        vel = _np(free.get_dofs_velocity()).reshape(-1)
        out["seated_plug"] = {"port": SEATED_PORT,
                              "backed_off_mm": round(float(pos[1] - E.seat_pos(SEATED_PORT)[1]) * 1e3, 3),
                              "lateral_mm": round(float(pos[0] - E.seat_pos(SEATED_PORT)[0]) * 1e3, 3),
                              "drop_mm": round(float(pos[2] - E.seat_pos(SEATED_PORT)[2]) * 1e3, 3),
                              "tab_deg": round(float(np.degrees(_np(free.get_dofs_position([_tab_dof(free)]))[0])), 2),
                              "v_mm_s": round(float(np.linalg.norm(vel[:3])) * 1e3, 3),
                              "w_rad_s": round(float(np.linalg.norm(vel[3:6])), 4),
                              "t_s": round(n * dt, 2)}
    out["curve"] = a
    return out


def summarize(a: np.ndarray) -> dict:
    """ContactBench's ``run_probe`` metrics on probe rows (t, phase, nose depth mm, force out N, tab deg, pull N,
    press N.m), plus the sliding force, the minimum force, where the lips meet the tab and where the snap ends."""
    def ph(name):
        return a[a[:, 1] == PHASES.index(name)]
    ins, hold, light, strong, press, ppull = (ph(n) for n in ("insert", "hold", "light_pull", "strong_pull", "press",
                                                               "pressed_pull"))
    d_seat = float(np.median(hold[-max(1, len(hold) // 3):, 2])) if len(hold) else float("nan")
    seated = abs(d_seat - SEAT_DEPTH_MM) <= SEAT_TOL * 1e3
    pre = ins[ins[:, 2] < SEAT_DEPTH_MM - 0.3] if len(ins) else ins
    peak = float(np.max(pre[:, 3])) if len(pre) else float("nan")
    i_pk = int(np.argmax(pre[:, 3])) if len(pre) else 0
    snap = float(np.max(ins[:, 4])) if len(ins) else 0.0
    tab_seat = float(np.median(hold[-max(1, len(hold) // 3):, 4])) if len(hold) else float("nan")
    lw = light[light[:, 5] >= 0.95 * F_LIGHT] if len(light) else light
    light_rise = float(d_seat - np.min(light[:, 2])) if len(light) else float("nan")
    light_held = bool(len(lw) and light_rise < LIGHT_RISE_MAX * 1e3 and np.min(lw[:, 2]) > d_seat - 1.5)
    strong_rise = float(d_seat - np.min(strong[:, 2])) if len(strong) else float("nan")
    held_max = float(np.max(strong[strong[:, 2] > d_seat - 1.5, 5])) if len(strong) else 0.0
    press_deg = float(np.max(press[:, 4])) if len(press) else 0.0
    extracted = float(d_seat - np.min(ppull[:, 2])) if len(ppull) else 0.0
    pp = ppull[(ppull[:, 2] < d_seat - 0.3) & (ppull[:, 2] > d_seat - 3.0)] if len(ppull) else ppull
    resist = float(np.max(-pp[:, 3])) if len(pp) else 0.0
    released = extracted >= EXTRACT_MIN * 1e3
    snapped = snap >= 12.0 and tab_seat < 8.0
    rein, done = ph("reinsert"), ph("done")
    relatched = bool(len(done) and abs(float(np.median(done[:, 2])) - SEAT_DEPTH_MM) <= SEAT_TOL * 1e3
                     and len(rein) and float(np.max(rein[:, 4])) >= 12.0 and float(np.median(done[:, 4])) < 8.0)
    ok = bool(np.isfinite(a).all() and seated and snapped and light_held and released and relatched
              and peak < PEAK_MAX)
    fd = {}
    for d in (2, 4, 6, 8, 10, 11, 12, 13, 14, 14.5):
        if len(ins) and d < ins[:, 2].max():
            fd[f"{d:g}mm"] = round(float(np.interp(d, ins[:, 2], ins[:, 3])), 2)
    # beyond ContactBench's report: sliding force, the minimum (shoulder down the lips), contact, snap
    sl = ins[(ins[:, 2] > 2.0) & (ins[:, 2] < 4.5)]
    sliding = float(np.median(sl[:, 3])) if len(sl) else float("nan")
    mn = ins[(ins[:, 2] > 10.0) & (ins[:, 2] < SEAT_DEPTH_MM - 0.05)]
    i_mn = int(np.argmin(mn[:, 3])) if len(mn) else 0
    touch = ins[ins[:, 4] > 0.5]
    i_tmax = int(np.argmax(ins[:, 4])) if len(ins) else 0
    after = ins[i_tmax:]
    down = after[after[:, 4] <= tab_seat + 0.5]
    return {"pass": ok, "seated": bool(seated), "depth_seated_mm": round(d_seat, 3),
            "sliding_N": round(sliding, 3),
            "peak_N": round(peak, 2), "peak_at_depth_mm": round(float(pre[i_pk, 2]), 2) if len(pre) else None,
            "min_N": round(float(mn[i_mn, 3]), 2) if len(mn) else None,
            "min_at_depth_mm": round(float(mn[i_mn, 2]), 2) if len(mn) else None,
            "contact_at_depth_mm": round(float(touch[0, 2]), 2) if len(touch) else None,
            "force_at_depth_N": fd,
            "tab_max_deg": round(snap, 2), "tab_max_at_depth_mm": round(float(ins[i_tmax, 2]), 2) if len(ins) else None,
            "snap_mm_before_seat": round(SEAT_DEPTH_MM - float(down[0, 2]), 2) if len(down) else None,
            "tab_seated_deg": round(tab_seat, 2), "snapped_in": bool(snapped),
            "light_rise_mm": round(light_rise, 3), "light_held": light_held,
            "strong_held_N": round(held_max, 1), "strong_rise_mm": round(strong_rise, 3),
            "press_tab_deg": round(press_deg, 2), "press_force_at_mouth_N": round(PRESS_TORQUE / PRESS_LEVER, 1),
            "pressed_extracted_mm": round(extracted, 2), "released": bool(released),
            "pressed_resistance_N": round(resist, 2),
            "reinsert_tab_max_deg": round(float(np.max(rein[:, 4])), 2) if len(rein) else None,
            "reinsert_depth_mm": round(float(np.median(done[:, 2])), 3) if len(done) else None,
            "reinsert_tab_deg": round(float(np.median(done[:, 4])), 2) if len(done) else None,
            "relatched": relatched}


def frames(a: np.ndarray, hz: float = FRAME_HZ) -> np.ndarray:
    """Probe rows averaged over ContactBench's frames (1/hz; the phase and time of a frame's last row): the force a
    60 Hz reading of the probe averages, through Genesis's step-to-step contact chatter."""
    k = np.floor((a[:, 0] - a[0, 0]) * hz + 1e-9).astype(int)
    k = k * len(PHASES) + a[:, 1].astype(int)                    # a frame never mixes phases
    _, start = np.unique(k, return_index=True)
    out = []
    for i0, i1 in zip(np.sort(start), list(np.sort(start)[1:]) + [len(a)]):
        r = a[i0:i1]
        row = r.mean(axis=0)
        row[0], row[1] = r[-1, 0], r[-1, 1]
        out.append(row)
    return np.array(out)


def reference() -> dict:
    """ContactBench's probe rows (``force-bench kit check``) through :func:`summarize`."""
    a = np.loadtxt(CB_CSV, delimiter=",", skiprows=1)
    return summarize(a)


# ── tab law: the hinge without contact ───────────────────────────────────────────────────────────────────────────
def tab_law(dt: float = 1e-3, backend: str = "cpu", ramp_s: float = 2.0, t_max: float = PRESS_TORQUE,
            release_deg: float = 10.0) -> dict:
    """The probe plug alone, held by its drive: a hinge torque ramped 0 -> ``t_max`` -> 0 (quasi-static: line fits
    of the two ramps, averaged, give K; the angle under ``t_max`` is the stop), then the tab released from
    ``release_deg`` (log decrement and period: omega and zeta of the conditioned hinge)."""
    gs = init(backend)
    tmp = _tmpdir()
    xml, _ = probe_plug_xml(tmp / "probe_plug.xml", lift=0.05)
    scene = make_scene(gs, dt, gravity=False)
    probe = scene.add_entity(gs.morphs.MJCF(file=str(xml)))
    scene.build()
    pdof, tdof = probe.get_joint("probe").dofs_idx_local[0], _tab_dof(probe)
    probe.set_dofs_kp(np.array([DRIVE_KP]), [pdof])
    probe.set_dofs_kv(np.array([DRIVE_KV]), [pdof])
    probe.control_dofs_position(np.array([0.0]), [pdof])
    n_ramp, n_hold = int(round(ramp_s / dt)), int(round(0.3 / dt))
    seq = np.concatenate([np.zeros(n_hold), np.linspace(0, t_max, n_ramp), np.full(n_hold, t_max),
                          np.linspace(t_max, 0, n_ramp), np.zeros(n_hold)])
    rows = []
    for i, T in enumerate(seq):
        probe.control_dofs_force(np.array([T]), [tdof])
        scene.step()
        rows.append((i * dt, T, float(_np(probe.get_dofs_position([tdof])).reshape(-1)[0])))
    a = np.array(rows)
    t, T, th = a.T
    K, stop = E.KE_TAB, E.TAB_LIMIT[1]
    up = (t > n_hold * dt) & (t < (n_hold + n_ramp) * dt)
    dn = (t > (2 * n_hold + n_ramp) * dt) & (t < (2 * n_hold + 2 * n_ramp) * dt)
    inner = (th > np.radians(2.0)) & (th < stop - np.radians(2.0))
    ku, cu = np.polyfit(th[up & inner], T[up & inner], 1)
    kd_, cd = np.polyfit(th[dn & inner], T[dn & inner], 1)
    held = th[(t > (n_hold + n_ramp) * dt) & (t < (2 * n_hold + n_ramp) * dt)]
    # release from release_deg: free oscillation about 0
    probe.control_dofs_force(np.array([0.0]), [tdof])
    probe.set_dofs_position(np.array([np.radians(release_deg)]), [tdof])
    probe.set_dofs_velocity(np.array([0.0]), [tdof])
    ring = []
    for i in range(int(round(0.15 / dt))):
        scene.step()
        ring.append((i * dt, float(_np(probe.get_dofs_position([tdof])).reshape(-1)[0])))
    r = np.array(ring)
    c = r[:, 1]
    pk = [i for i in range(1, len(c) - 1) if c[i] > c[i - 1] and c[i] >= c[i + 1] and c[i] > 0] if len(c) > 2 else []
    period = float(np.mean(np.diff(r[pk, 0]))) if len(pk) >= 2 else float("nan")
    zeta = float("nan")
    if len(pk) >= 2:
        dl = np.log(c[pk[0]] / c[pk[1]])
        zeta = float(dl / np.sqrt(4 * np.pi ** 2 + dl ** 2))
    zc = np.nonzero(np.diff(np.sign(c)) != 0)[0]
    if not np.isfinite(period) and len(zc) >= 2:
        period = float(2 * np.mean(np.diff(r[zc, 0])))
    cond = cb.variant(ASSET).params["conditioning"]
    wd = 2 * np.pi / period if np.isfinite(period) else float("nan")
    w0 = wd / np.sqrt(1 - zeta ** 2) if np.isfinite(zeta) and zeta < 1 else float("nan")
    return {"dt": dt, "K": K, "K_fit": round(0.5 * (ku + kd_), 4), "K_fit_up_down": [round(ku, 4), round(kd_, 4)],
            "offset_fit_Nm": round(0.5 * (cu + cd), 5), "stop_deg": round(float(np.degrees(stop)), 3),
            "angle_at_T_max_deg": round(float(np.degrees(np.median(held[len(held) // 2:]))), 3), "T_max": t_max,
            "rest_deg_after": round(float(np.degrees(th[-1])), 4),
            "omega_rad_s": round(w0, 1), "omega_expected": round(cond["omega_rad_s"], 1),
            "zeta": round(zeta, 3), "zeta_expected": round(cond["zeta"], 3), "finite": bool(np.isfinite(a).all()),
            "curve": a, "ring": r}


# ── settle: a free plug left in port 3 ───────────────────────────────────────────────────────────────────────────
#: s, as long as the free plug sits in port 3 during ContactBench's probe (its 0.77 mm, 3.5 deg are read at the end)
SETTLE_T = 10.8


def settle(dt: float = 1e-3, backend: str = "cpu", t_end: float = SETTLE_T, port: int = SEATED_PORT,
           tab0: float = E.SEAT_TAB_RAD, lift: float = 0.0) -> dict:
    """The slot and a free plug seated in ``port``, its tab at ``tab0``, gravity: the tab's spring pushes the plug out
    over the roof ramp until the shoulder sits on the lips.  Genesis's soft friction lets the plug creep there (0.1 to
    0.3 mm/s), so ``t_settled_s`` is when it came within 0.02 mm of where it ends."""
    gs = init(backend)
    v = cb.variant(ASSET)
    scene = make_scene(gs, dt, gravity=True)
    scene.add_entity(cb.morph(v, "slot"))
    p_seat = E.seat_pos(port)
    plug = scene.add_entity(cb.morph(v, "plug", pos=tuple(E.seat_pos(port, lift))))
    scene.build()
    tdof = _tab_dof(plug)
    plug.set_dofs_position(np.array([tab0]), [tdof])
    rows = []
    every = max(1, int(round(5e-3 / dt)))
    n = int(round(t_end / dt))
    for i in range(n):
        scene.step()
        if i % every == 0 or i == n - 1:
            pos = _np(plug.get_pos()).reshape(-1)
            vel = _np(plug.get_dofs_velocity()).reshape(-1)
            q = float(_np(plug.get_dofs_position([tdof])).reshape(-1)[0])
            rows.append(((i + 1) * dt, *((pos - p_seat) * 1e3), np.degrees(q), np.linalg.norm(vel[:3]) * 1e3,
                         np.linalg.norm(vel[3:6])))
    a = np.array(rows)
    last = a[a[:, 0] > a[-1, 0] - 0.2]
    away = np.nonzero(np.abs(a[:, 2] - a[-1, 2]) > 0.02)[0]
    return {"dt": dt, "port": port, "t_end": t_end, "backed_off_mm": round(float(a[-1, 2]), 3),
            "t_settled_s": round(float(a[away[-1] + 1, 0] if len(away) and away[-1] + 1 < len(a) else a[0, 0]), 2),
            "backed_off_drift_last_0.2s_mm": round(float(last[:, 2].max() - last[:, 2].min()), 4),
            "lateral_mm": round(float(a[-1, 1]), 3), "drop_mm": round(float(a[-1, 3]), 3),
            "tab_deg": round(float(a[-1, 4]), 2), "v_mm_s": round(float(a[-1, 5]), 3), "w_rad_s": round(float(a[-1, 6]), 4),
            "at_rest": bool(a[-1, 5] < 5.0 and a[-1, 6] < 0.5), "finite": bool(np.isfinite(a).all()), "curve": a}


# ── check: each role and the mechanism, as check.py would ────────────────────────────────────────────────────────
def check(dt: float = 1e-3, backend: str = "cpu") -> dict:
    """``check.py``'s criteria per role: the plug (free, with its tab) dropped 1 mm onto a plane comes to rest on it,
    tab at rest; a 20 mm cube dropped on the slot rests on it; and the plug seated in port 3 comes to rest."""
    gs = init(backend)
    from scripts.assets.contactbench.check import _cube_xml

    v = cb.variant(ASSET)
    out = {"dt": dt}
    # plug role: free
    lo = np.asarray(v.entry["bodies"]["plug"]["bounds"][0])
    scene = make_scene(gs, dt, gravity=True)
    scene.add_entity(gs.morphs.Plane())
    plug = scene.add_entity(cb.morph(v, "plug", pos=(0.0, 0.0, -lo[2] + 0.001)))
    scene.build()
    for _ in range(int(round(1.5 / dt))):
        scene.step()
    vel = _np(plug.get_dofs_velocity()).reshape(-1)
    aabb = _np(plug.get_AABB()).reshape(2, 3)
    q_tab = float(_np(plug.get_dofs_position([_tab_dof(plug)])).reshape(-1)[0])
    r = {"lin_speed": float(np.linalg.norm(vel[:3])), "ang_speed": float(np.linalg.norm(vel[3:6])),
         "z_min": float(aabb[0, 2]), "tab_deg": float(np.degrees(q_tab)), "finite": bool(np.isfinite(vel).all())}
    r["pass"] = bool(r["finite"] and r["lin_speed"] < 5e-3 and r["ang_speed"] < 0.1 and abs(r["z_min"]) < 1.5e-3
                     and abs(r["tab_deg"]) < 0.5)
    out["plug"] = r
    # slot role: fixture, a cube dropped on its top
    lo, hi = (np.asarray(b) for b in v.entry["bodies"]["slot"]["bounds"])
    scene = make_scene(gs, dt, gravity=True)
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(cb.morph(v, "slot", pos=(0.0, 0.0, -lo[2])))
    tmp = _tmpdir()
    top = hi[2] - lo[2]
    cube = scene.add_entity(gs.morphs.MJCF(file=str(_cube_xml(tmp / "cube.xml")), pos=(0.0, 0.0, top + 0.03)))
    scene.build()
    for _ in range(int(round(1.5 / dt))):
        scene.step()
    cp = _np(cube.get_pos()).reshape(-1)
    cv = _np(cube.get_dofs_velocity()).reshape(-1)
    out["slot"] = {"cube_z": float(cp[2]), "fixture_top": float(top), "cube_speed": float(np.linalg.norm(cv[:3])),
                   "cube_on_fixture": bool(cp[2] > top + 0.0095), "finite": bool(np.isfinite(cp).all())}
    out["slot"]["pass"] = bool(out["slot"]["finite"] and out["slot"]["cube_speed"] < 2e-2
                               and out["slot"]["cube_on_fixture"])
    # mechanism: the plug seated in port 3
    s = settle(dt, backend, t_end=1.5)
    s.pop("curve")
    s["pass"] = bool(s["finite"] and s["at_rest"] and 0.0 <= s["tab_deg"] <= np.degrees(E.TAB_LIMIT[1])
                     and s["backed_off_mm"] < 1.0)
    out["seated"] = s
    out["pass"] = all(out[k]["pass"] for k in ("plug", "slot", "seated"))
    return out


# ── sweep: every probe at every dt, each in its own process ──────────────────────────────────────────────────────
def _run_sub(args: list[str]) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", "scripts.assets.contactbench.probes_ethernet", *args], cwd=REPO,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def sweep(dts, out: Path, probes=("insert", "tab_law", "settle", "check"), jobs: int = 12, run: bool = True) -> dict:
    """Every probe at every dt, each in its own process (``run=False``: only collect the JSON files in ``out``)."""
    out.mkdir(parents=True, exist_ok=True)
    todo = [(p, dt) for dt in dts for p in probes] if run else []
    running: list = []
    while todo or running:
        while todo and len(running) < jobs:
            p, dt = todo.pop(0)
            f = out / f"{p}_dt{dt * 1e3:g}ms.csv"
            running.append((p, dt, _run_sub([p, "--dt", f"{dt:g}", "--out", str(f)])))
        time.sleep(1.0)
        still = []
        for p, dt, proc in running:
            if proc.poll() is None:
                still.append((p, dt, proc))
            elif proc.returncode != 0:
                print(f"{p} dt {dt}: exit {proc.returncode}\n{proc.stdout.read()[-3000:]}", flush=True)
        running = still
    table = {"reference": REFERENCE, "reference_from_csv": reference() if CB_CSV.exists() else None}
    for dt in dts:
        for p in probes:
            f = out / f"{p}_dt{dt * 1e3:g}ms.json"
            if f.exists():
                table.setdefault(p, {})[f"{dt * 1e3:g}ms"] = json.loads(f.read_text())
    (out / "sweep.json").write_text(json.dumps(table, indent=1))
    return table


def comparison(table: dict) -> list[tuple]:
    """(quantity, reference, {dt: value}) rows: the insert probe's numbers (frame-averaged force), its force at
    depth, the free plug's rest (from ``settle``) and the hinge law (``tab_law``)."""
    rows = []
    ins, st, tl = table.get("insert", {}), table.get("settle", {}), table.get("tab_law", {})
    for k, ref in REFERENCE.items():
        if k == "force_at_depth_N":
            for d, f in ref.items():
                rows.append((f"force_at_{d}_N", f, {dt: r["force_at_depth_N"].get(d) for dt, r in ins.items()}))
        elif k.startswith("seated_"):
            kk = k.replace("seated_", "")
            rows.append((k, ref, {dt: (r.get("seated_plug") or {}).get(kk) for dt, r in ins.items()}))
            rows.append((k + " (settle)", ref, {dt: r.get(kk) for dt, r in st.items()}))
        else:
            rows.append((k, ref, {dt: r.get(k) for dt, r in ins.items()}))
    rows.append(("peak_N (instantaneous)", REFERENCE["peak_N"], {dt: r["instantaneous"]["peak_N"] for dt, r in
                                                                ins.items()}))
    rows.append(("min_N (instantaneous)", REFERENCE["min_N"], {dt: r["instantaneous"]["min_N"] for dt, r in
                                                              ins.items()}))
    rows.append(("tab K_fit", E.KE_TAB, {dt: r.get("K_fit") for dt, r in tl.items()}))
    rows.append(("tab stop under 0.32 N.m deg", round(float(np.degrees(E.TAB_LIMIT[1])), 2),
                 {dt: r.get("angle_at_T_max_deg") for dt, r in tl.items()}))
    rows.append(("tab omega rad/s", 250.0, {dt: r.get("omega_rad_s") for dt, r in tl.items()}))
    rows.append(("tab zeta", round(float(E.ZETA), 3), {dt: r.get("zeta") for dt, r in tl.items()}))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", choices=["insert", "tab_law", "settle", "check", "kinematics", "reference", "sweep",
                                      "table"])
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--dts", type=float, nargs="*", default=[5e-4, 1e-3, 2e-3])
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--z-clear", type=float, default=Z_CLEAR, help="insert: raise the probe plug [m]")
    ap.add_argument("--no-seated", action="store_true", help="insert: no free plug in port 3")
    ap.add_argument("--latch-zeta", type=float, default=None, help="insert: override the latch geoms' damping ratio")
    ap.add_argument("--kv-stroke", type=float, default=DRIVE_KV_STROKE, help="insert: drive damping while stroking")
    ap.add_argument("--t-end", type=float, default=SETTLE_T, help="settle: duration [s]")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.probe in ("sweep", "table"):
        t = sweep(a.dts, a.out or OUT / "sweep", jobs=a.jobs, run=a.probe == "sweep")
        for k, ref, vals in comparison(t):
            dev = {dt: (f"{100 * (v / ref - 1):+.0f}%" if isinstance(v, (int, float)) and isinstance(ref, (int, float))
                        and not isinstance(v, bool) and ref else "") for dt, v in vals.items()}
            print(f"{k:30s} ref {ref!s:>8s}  " + "  ".join(f"{dt}: {v} {dev[dt]}" for dt, v in vals.items()))
        return
    if a.probe == "kinematics":
        k = E.latch_kinematics()
        r = {"collision_hulls": {x: y for x, y in k.items() if x not in ("depth_mm", "theta_deg")},
             "reference": REFERENCE_KINEMATICS, "measure": E.measure(), "seat_travel_mm": round(E.seat_travel() * 1e3, 3)}
        curve = np.stack([k["depth_mm"], k["theta_deg"]], 1)
        header = "depth_mm_from_seat_neg,theta_min_deg"
    elif a.probe == "reference":
        r = reference()
        curve = np.loadtxt(CB_CSV, delimiter=",", skiprows=1)
        header = CSV_HEADER
    elif a.probe == "insert":
        r = insert(a.dt, a.backend, seated=not a.no_seated, z_clear=a.z_clear, kv_stroke=a.kv_stroke,
                   latch_zeta=a.latch_zeta, verbose=a.verbose)
        curve = r.pop("curve")
        header = CSV_HEADER
    elif a.probe == "tab_law":
        r = tab_law(a.dt, a.backend)
        curve = r.pop("curve")
        r.pop("ring")
        header = "t,torque_Nm,theta_rad"
    elif a.probe == "settle":
        r = settle(a.dt, a.backend, t_end=a.t_end)
        curve = r.pop("curve")
        header = "t,dx_mm,backed_off_mm,dz_mm,tab_deg,v_mm_s,w_rad_s"
    else:
        r = check(a.dt, a.backend)
        curve = None
        header = ""
    out = a.out or OUT / f"{a.probe}_dt{a.dt * 1e3:g}ms.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if curve is not None:
        np.savetxt(out, curve, delimiter=",", header=header, comments="")
    out.with_suffix(".json").write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
