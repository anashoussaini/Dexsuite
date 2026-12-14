"""Threaded pairs of the ContactBench kit, INSTALLED: the static part fixed, the threaded part on a helical joint.

    python -m scripts.assets.contactbench.mechanisms.thread [--only cap,bulb,nut,nut_block,screw] [--jobs 8]

writes, next to the rigid files of the STATIC part (which stay as they are):

    bottle_<n>/<t>.installed.xml                          cap screwed onto its bottle (same asset and variant)
    lightbulb_slot/<t>.installed-lightbulb_<n>-<d>.xml    a bulb of the same thread (t) in the slot
    bolt/<l>.installed-nut.xml                            the nut on a 7 / 8 / 9 revolution bolt, seated on the head
    toy_assembly_block/toy_assembly_block.installed-screw-<l>.xml
                                                          the screw in the block's +x hole, the nut captive below
    toy_assembly_block/toy_assembly_block.installed-bolt-llong-nut.xml
                                                          ContactBench's bolt_block: the long bolt captive in the
                                                          -x hole, the nut on it seated on the block's top face

and records them in the static variant's manifest entry under ``installed`` (a table like ``door_variants``), merged
under build.py's lock.  ``measure`` (``_thread_geom``) takes every number from the CAD; this module turns them into
the joint model and the run-time friction hook ``ThreadFriction``.

THE JOINT MODEL (every pair).  Static body welded to the world (frame = the rigid file's body frame of the static
asset, so an installed file drops in where the rigid one stood); the moving part a child body (frame = ITS rigid
file's body frame, at the seated pose) on a slide ``<role>_rise`` and a hinge ``<role>_turn``, both along the thread
axis pointing away from the seat, coupled by a joint equality ``<role>_helix``: right-hand thread, the part rises
lead / 2 pi per radian counter-clockwise (seen from the free end).  qpos 0 = seated; ``set_turns`` places it.

* The equality is written hinge-first (``joint1`` = hinge, ``joint2`` = slide, ``polycoef 0 2pi/lead``).  Genesis
  0.4.3 regularises a joint equality with ``(invweight1 + invweight2)(1 - imp)/imp`` and ignores the polynomial's
  slope; slide-first, the 0.74 mm/rad slope makes the coupling ~800x softer than requested (the cap spun at the seat
  without advancing: measured, spike 1); hinge-first it is as stiff as MuJoCo's.
* No axial play (a third dof would make the seat soft): the joint follows the NOMINAL helix, ridges centred in their
  grooves, and the real part stays within half the play of it.  The play itself is recorded (``take_up_deg``: the
  free turning at the seat, 93-226 deg; ContactBench: 2.9 mm / 224 deg at 2 revolutions, 0.6 mm / 92 deg at 4).
* Seat = the slide's lower limit (z = 0, solimplimit 0.9999): exact seated position, no seat
  contact pair (the static and moving collision pieces overlap in the threads and are excluded from each other).
* Past the thread end: the slide's upper limit at DISENGAGEMENT (``disengage_turns`` x lead, the rise after which the
  two full-depth threaded zones no longer overlap axially); ``info`` gives the angle, and ``ThreadFriction.disengaged``
  says when an environment may swap the part for its free rigid file (same body frame).
* Conditioning: hinge armature tops the part's own axial inertia up to ``I_MIN`` (frictionloss creeps at
  invweight (1 - d)/d tau / b; at d 0.9999, b = 2/(0.9999 x 4 ms) and 1.2e-6 kg m^2 a 5 mN.m probe creeps 0.05 deg/s);
  for the pairs a rigid tool drives (the toy block's screws, 1.6-1.7 g, and the bolts' nuts, 0.95 g), slide armature
  tops the part's mass along the thread up to ``M_MIN`` = 100 g.  The hinge-first helix row's diagonal is
  1/I + (2 pi/lead)^2/m, about 4e9 on a 1.7 g screw against about 1e2 for a contact row, and in float32 (the default
  precision) the solver then let go of the helix for a few steps at a time: the Allen key's socket, pressing at
  0.1-0.3 N, sent the screw 25.6 mm up its slide at 12.8 m/s in one 2 ms step (the equality then read 17 kN) and
  into the pads; a nut under the wrench slipped 68 times in one episode, at up to 1.1 m/s and 2.2 mm off the helix.
  Topped up to 10 g (ContactBench's screw carrier, ``appendix_tasks/_allen_key.CARRIER_MASS``) the run-away was gone
  (82 tool episodes, seeds 0-7: 41/41 against 39/41) but the nut still slipped 25 times (1.0 m/s, 2.1 mm); at 100 g,
  5 times at 0.12 m/s and 0.23 mm, all in the first 1.5 mm of thread; in float64 never (helix within 15 um).  The
  armature adds m L^2 to the turning inertia, 1.2 % of the screw's and the nut's I/L^2 of 8-30 kg; the slide's
  limits keep the stiffness, damping, virtual mass and ratchet time they have on the part's own mass (their solimp,
  timeconst and dampratio are set from m_z / m, below).
  Caps and bulbs, held by the pads' soft contacts, show no slips in
  float32 and are left as built.  solimp 0.9999 on the joints (0.99 creeps 100x faster and let the preload of a
  seated cap leak away in a second).

THREAD FRICTION (``ThreadFriction``, called around every ``scene.step``): Genesis has no friction proportional to a
constraint force, so the hook sets the hinge's ``frictionloss`` each step from the load of the previous step: on the
seat (slide below its lower limit) the seat's normal force k x (k = ``conditioning.seat.k_N_per_m``, x the
penetration: smooth, where the helix equality's share of a seated part's load jumps from step to step whenever the
friction row toggles between stick and slip, which made the friction chatter during tightening), off it the thread's
axial load |F| = |f_eq| / L from the helix equality's constraint force:

* cap / bulb / nut (Coulomb, from the CAD thread form and the kit's mu):
      running   frictionloss = TAU0 + MU_T |F|                      MU_T = mu r_m / cos(beta)  (flank friction)
      seated    frictionloss = TAU0 + (MU_T + MU_S) max(|F|, F_mem)    MU_S = mu r_s            (seat face)
  F_mem is the largest thread load seen while seated (the preload; |F| low-passed over MEMORY_TC = 50 ms so that
  the impact of a part dropping onto its seat is not remembered), kept until the part backs off ``RELEASE_DEG``:
  the solver's soft friction creeps, and without the memory the creep unloads the stiff seat, which lowers the
  friction, which speeds the creep (a seated cap let go of a 44 mN.m probe within 2 s: spike 5).  Tightening with a
  torque T builds F = (T - TAU0) / (MU_T + MU_S + L) and the part then breaks loose at F (MU_T + MU_S - L).
* screw: ContactBench's ThreadModel constants (``_screwdriver_table``) in the same law: TAU0 = TAU_RUN0, MU_T =
  MU_RUN, viscous SCREW_KD, and a seat arm MU_S chosen so that breakaway = PRELOAD_FRAC (0.7) x the seating torque
  (ContactBench sets the preload to 0.7 x the measured seating torque); the remembered seat load is clamped to the
  loads of PRELOAD_MIN / PRELOAD_MAX (8 / 40 mN.m) and released after LOOSE_FREE_DEG, as there.  ContactBench's
  helix is a 3e4 N/m spring between two hard stops; here the coupling is the stiff equality and the seat the limit.

Without the hook the file's constant ``frictionloss`` is the running friction under the part's own weight.

PRELOAD RATCHET (a property of Genesis's soft friction, measured in probes_thread): a seated part held at a torque
T creeps at w = (1 - d) TIMECONST tau_f / (2 I) (tau_f = T - L F, the share friction carries; d = 0.9999 is Genesis's
IMP_MAX), and the creep compresses the seat (stiffness k = m / ((1 - d) tc_seat^2) N/m, m the part's own mass), so
the seat's share L F grows towards T with the time constant T_r = 2 I tc_seat^2 / (m L^2 TIMECONST).  With the 4 ms seat a
cap's T_r is 3.7 s (+14 N/s at 50 mN.m: a 1 s hold multiplies the 2.9 N preload by six); the seat's timeconst is set
per pair to give T_r >= RATCHET_T (caps and bulbs 4-11 ms, e.g. bottle-1 t2 9.3 ms and 7 N/deg, the bulbs 40-420
N/deg; ContactBench's seat: 'tens of N per degree'; nut and screw keep 4 ms, T_r 41-73 s).  A hand that tightens and lets go gets the friction law's preload; one that keeps pushing
adds about T / (L T_r) N per second (``conditioning.ratchet``).
Measured numbers: ``probes_thread.py``; the decisions and their numbers: the module docstring of ``_thread_geom``
and the manifest entries' ``provenance``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import mjcf, rigid
from ..naming import asset_slug, variant_slug
from . import _thread_geom as G

MM = 1e-3
G_ACC = 9.81
SOLIMP_JOINT = "0.9999 0.9999 0.001 0.5 2"   # friction + limits (Genesis uses the joint's solimplimit for both)
TIMECONST = 0.004                          # s: >= 2 dt for dt <= 2 ms, so the files behave alike at 1 and 2 ms
RATCHET_T = 20.0                           # s: the seat is made soft enough that a held stall torque creeps the seat
                                           # load up at most (hand torque) / (L x RATCHET_T) per second, see below
I_MIN = 1.2e-6                             # kg m^2 hinge conditioning (axial inertia floor), see the docstring
M_MIN = {"screw": 0.100, "nut": 0.100, "nut_block": 0.100}   # kg slide conditioning per pair kind (mass floor
                                           # along the thread for the tool-driven pairs), see the docstring
SEAT_TOL_DEG = 1.0                         # seated = within 1 deg of the seat (ContactBench SEAT_TOL)
RELEASE_DEG = 10.0                         # preload memory released this far off the seat (ContactBench LOOSE_FREE_DEG)
TAU0 = 1.0e-6                              # N.m numerical floor of the Coulomb pairs (keeps the friction row alive)

# ContactBench _screwdriver_table.py (the kit screw in the toy block, tasks 13-16; MIT, Copyright (c) 2026 Yixuan Wang)
CB_SCREW = dict(PITCH_mm=2.34, TAU_RUN0=0.0015, MU_RUN=0.0015, SCREW_KD=0.002, PRELOAD_FRAC=0.7, PRELOAD_MIN=0.008,
                PRELOAD_MAX=0.040, LOOSE_PRELOAD0=0.020, LOOSE_FREE_DEG=10.0, PROBE_TAU=0.005, UNENGAGED_RISE_mm=4.0,
                SCREW_ARMATURE=2.0e-7)
CB_THREAD = dict(ENGAGED_LEN_mm=9.4, PLAY_2REV_mm=2.9, PLAY_4REV_mm=0.6, LEADS_mm={"2": 4.665, "2.5": 3.75, "3": 3.13,
                 "3.5": 2.68, "4": 2.34}, TURNS_SIM={"cap_2rev": 1.96, "cap_4rev": 3.85, "bulb_2rev": 1.95,
                                                     "bulb_4rev": 3.83})


# ── names ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def static_key(kind: str, choice: dict) -> tuple[str, dict]:
    """(static asset key, its variant choice) of a pair: the folder and manifest entry the file goes to."""
    if kind == "cap":
        return choice["asset"], {"Amount of rotation to tighten": choice["t"]}
    if kind == "bulb":
        return "lightbulb-slot", {"Amount of rotation to tighten": choice["t"]}
    if kind == "nut":
        return "bolt", {"Bolt length": choice["l"]}
    return "toy-assembly-block", {}


def names(kit, kind: str, choice: dict) -> dict:
    """File name, installed-table key and body roles of a pair (Names grammar: docs/contactbench.md)."""
    skey, sch = static_key(kind, choice)
    sa = kit[skey]
    svar = variant_slug(sa.groups, sch) if sa.groups else ""
    stem = svar or asset_slug(skey)
    if kind == "cap":
        key, roles = "installed", ("bottle", "cap")
    elif kind == "bulb":
        ba = kit[choice["asset"]]
        d = variant_slug(ba.groups[:1], {"Lightbulb geometry": choice["d"]})
        key, roles = f"installed-{asset_slug(choice['asset'])}-{d}", ("lightbulb_slot", "lightbulb")
    elif kind == "nut":
        key, roles = "installed-nut", ("bolt", "nut")
    elif kind == "nut_block":
        key, roles = f"installed-bolt-{variant_slug(kit['bolt'].groups, {'Bolt length': choice['l']})}-nut", \
            ("toy_assembly_block", "nut")
    else:
        key, roles = f"installed-screw-{variant_slug(kit['screw'].groups, {'Screw length': choice['l']})}", \
            ("toy_assembly_block", "screw")
    return {"static_asset": skey, "static_variant": svar, "file": f"{stem}.{key}.xml", "key": key,
            "static_role": roles[0], "moving_role": roles[1]}


# ── parameters ──────────────────────────────────────────────────────────────────────────────────────────────────────
def friction_params(kind: str, m: dict, pp: dict, mass: float) -> dict:
    """The hook's parameters with their provenance (N.m and N.m per N)."""
    lead = m["lead_mm"] * MM
    L = lead / (2 * np.pi)
    if kind == "screw":
        c = CB_SCREW
        f = c["PRELOAD_FRAC"]
        mt = c["MU_RUN"]
        ms = L * (1 + f) / (1 - f) - mt          # breakaway / seating torque = PRELOAD_FRAC (above TAU_RUN0)
        per = mt + ms - L
        out = {"mode": "coulomb", "tau0_Nm": c["TAU_RUN0"], "mu_thread_Nm_per_N": mt, "mu_seat_Nm_per_N": ms,
               "damping_Nms": c["SCREW_KD"], "release_deg": c["LOOSE_FREE_DEG"],
               "mem_min_N": c["PRELOAD_MIN"] / per, "mem_max_N": c["PRELOAD_MAX"] / per,
               "loose_preload0_Nm": c["LOOSE_PRELOAD0"], "probe_tau_Nm": c["PROBE_TAU"]}
        prov = {"tau0_Nm": "ContactBench _screwdriver_table TAU_RUN0",
                "mu_thread_Nm_per_N": "ContactBench MU_RUN (r_m 4.3 mm x mu_eff 0.35)",
                "mu_seat_Nm_per_N": "set so that breakaway = PRELOAD_FRAC (0.7) x seating torque, ContactBench's "
                                    "preload rule, as a Coulomb seat: (MU_T + MU_S - L)/(MU_T + MU_S + L) = 0.7",
                "mem_min_N / mem_max_N": "ContactBench PRELOAD_MIN / PRELOAD_MAX (8 / 40 mN.m of preload) as seat loads",
                "damping_Nms": "ContactBench SCREW_KD", "release_deg": "ContactBench LOOSE_FREE_DEG",
                "loose_preload0_Nm": "ContactBench LOOSE_PRELOAD0 (loosen runs start seated with it)"}
    else:
        mu = float(pp["mu"])
        beta = np.radians(m["flank_angle_deg"])
        r_m, r_s = m["r_m_mm"] * MM, m["seat_r_eff_mm"] * MM
        out = {"mode": "coulomb", "mu": mu, "tau0_Nm": TAU0, "mu_thread_Nm_per_N": mu * r_m / np.cos(beta),
               "mu_seat_Nm_per_N": mu * r_s, "damping_Nms": 0.0, "release_deg": RELEASE_DEG, "mem_min_N": 0.0,
               "mem_max_N": None,
               "r_m_mm": m["r_m_mm"], "r_seat_mm": m["seat_r_eff_mm"], "flank_angle_deg": m["flank_angle_deg"]}
        src = ("ContactBench _nut_table_scene NUT_MU" if kind in ("nut", "nut_block")
               else "kit sim.yaml mu (default 0.5: ContactBench's part friction)")
        prov = {"mu": src, "mu_thread_Nm_per_N": "mu x r_m / cos(beta): r_m = mean of the two crest radii, beta = load "
                                                 "flank angle (axial sections of the CAD)",
                "mu_seat_Nm_per_N": "mu x r_seat: area-weighted mean radius of the seat face (uniform pressure)",
                "tau0_Nm": "numerical floor; the unloaded running friction comes from the part's weight through F",
                "release_deg": "ContactBench LOOSE_FREE_DEG (the preload memory)"}
    out["seat_tol_deg"] = SEAT_TOL_DEG
    out["file_frictionloss_Nm"] = out["tau0_Nm"] + out["mu_thread_Nm_per_N"] * mass * G_ACC
    prov["file_frictionloss_Nm"] = "running friction under the part's own axial weight (used without the hook)"
    # what the hook predicts (for the probes and the docs)
    mt, ms = out["mu_thread_Nm_per_N"], out["mu_seat_Nm_per_N"]
    out["predicted"] = {"run_down_per_N_Nm": mt - L, "run_up_per_N_Nm": mt + L, "tighten_per_N_Nm": mt + ms + L,
                        "breakaway_per_N_Nm": mt + ms - L, "L_Nm_per_N": L}
    return {"friction": out, "provenance": prov}


# ── one pair ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _quat(R) -> list[float]:
    return list(mjcf.quat_from_matrix(np.asarray(R)))


def _asset_meshes(model: mjcf.Model, kit, asset, part, here: Path, report: dict) -> tuple[str, list[str]]:
    """The part's drawing and CoACD pieces, exported once into ITS asset's folder (as build.py does) and referenced
    from ``here`` by relative path (no copies: 45 bulbs in the slot folder)."""
    d = G_OUT() / asset_slug(asset.key)
    cache = rigid.PartCache(d, report)
    tmp = mjcf.Model("tmp")
    cache.visual(tmp, part)
    n = len(cache.pieces(tmp, part, rigid.decomp_for(asset)))

    def rel(f: str) -> str:
        return os.path.relpath(d / "meshes" / f, here / "meshes")

    vis = model.mesh(f"v_{part.name}", rel(f"visual/{part.name}.stl"))
    return vis, [model.mesh(f"c_{part.name}_{i:02d}", rel(f"collision/{part.name}/{i:02d}.obj")) for i in range(n)]


def G_OUT() -> Path:
    from ..build import OUT

    return OUT


def build_pair(kit, kind: str, choice: dict) -> tuple[str, str, str, dict]:
    """Write one installed file; returns (static asset key, static variant slug, installed key, manifest entry)."""
    nm = names(kit, kind, choice)
    here = G_OUT() / asset_slug(nm["static_asset"])
    pp = G.pair_parts(kit, kind, choice)
    m = G.measure(kit, kind, choice)
    report: dict = {}
    model = mjcf.Model(f"contactbench_{asset_slug(nm['static_asset'])}_{nm['file'][:-4].replace('.', '_')}")
    sa = kit[nm["static_asset"]]
    own = [(a, p, T) for a, p, T in pp["static"] if a.key == sa.key]
    tms = []
    for _a, p, T in own:
        tm = p.mesh()
        tm.apply_transform(T)
        tms.append(tm)
    lo = np.min([t.bounds[0] for t in tms], axis=0)
    hi = np.max([t.bounds[1] for t in tms], axis=0)
    O = 0.5 * (lo + hi)                                    # static body frame = the rigid file's (AABB centre)
    sb = mjcf.body(model.worldbody, nm["static_role"])
    s_meshes, s_mass = [], 0.0
    for a, p, T in pp["static"]:
        vis, col = _asset_meshes(model, kit, a, p, here, report)
        pos, quat = T[:3, 3] - O, _quat(T[:3, :3])
        mjcf.visual_geom(sb, f"{p.name}_visual", vis, p.rgb, pos=pos, quat=quat)
        mu = float(a.setting(p.name, "mu", kit.sim_defaults, 0.5))
        for i, c in enumerate(col):
            mjcf.collision_geom(sb, f"{p.name}_c{i:02d}", mu, mesh=c, pos=pos, quat=quat)
        tm = p.mesh()
        tm.apply_transform(T)
        tm.apply_translation(-O)
        s_meshes.append(tm)
        s_mass += kit.part_mass(a, p)
    s_inertia = mjcf.inertial(sb, s_meshes, s_mass)
    # the moving part at its seated pose, frame = its rigid file's body frame
    ma, mp, mT = pp["moving"]
    ax = np.array([pp["axis_xy"][0], pp["axis_xy"][1], 0.0])
    yaw, lift = np.radians(m["seat_yaw_deg"]), m["seat_lift_mm"] * MM
    Tseat = (_tr(ax) @ _tr((0.0, 0.0, lift)) @ _rz(yaw) @ _tr(-ax)) @ mT
    mm = mp.mesh()
    o_m = 0.5 * (mm.bounds[0] + mm.bounds[1])
    B = _tr(-O) @ Tseat @ _tr(o_m)
    mass = kit.part_mass(ma, mp)
    mb = mjcf.body(sb, nm["moving_role"], pos=B[:3, 3], quat=_quat(B[:3, :3]))
    shifted = mm.copy()
    shifted.apply_translation(-o_m)
    m_inertia = mjcf.inertial(mb, [shifted], mass)
    com = np.asarray(m_inertia["com"])
    Rb = B[:3, :3]
    n_body = Rb.T @ np.array([0.0, 0.0, 1.0])          # thread axis (away from the seat) in the body frame
    p_axis = Rb.T @ (np.array([ax[0], ax[1], 0.0]) - O + np.array([0.0, 0.0, B[2, 3] + O[2]]) - B[:3, 3])
    p_axis = p_axis - n_body * float(np.dot(p_axis, n_body))
    # axial inertia (about the thread axis through p_axis) -> conditioning armature
    el = mb.findall("inertial")[0]
    fi = [float(v) for v in el.get("fullinertia").split()]
    Ic = np.array([[fi[0], fi[3], fi[4]], [fi[3], fi[1], fi[5]], [fi[4], fi[5], fi[2]]])
    dcom = com - p_axis
    dperp = dcom - n_body * float(np.dot(dcom, n_body))
    I_axis = float(n_body @ Ic @ n_body + mass * float(np.dot(dperp, dperp)))
    arm = max(0.0, I_MIN - I_axis)
    arm_z = max(0.0, M_MIN.get(kind, 0.0) - mass)       # slide armature: the mass along the thread >= M_MIN
    m_z = mass + arm_z
    L_ = m["lead_mm"] * MM / (2 * np.pi)
    # the seat as built on the part's own mass m: timeconst tc0, dampratio 1, solimp d0 (SOLIMP_JOINT).  Genesis's
    # limit row (constraint/solver.py) has R = invweight (1 - d) / d, b = 2 / (d tc) and K = d / (d tc dr)^2, and it
    # sits on the part's turning inertia through the helix: a spring K / R and a damper b / R on the part's I / L^2
    # plus a virtual mass 1 / R = m d / (1 - d).  On the slide's mass m_z (invweight 1 / m_z) the row keeps R, b and K
    # as built at d = 1 / (1 + (1 - d0) / d0 m_z / m), tc = tc0 d0 / d, dr = sqrt(d / d0): the stiffness k, damping c,
    # virtual mass and ratchet time are the as-built ones.  (d0 kept, tc0 sqrt(m_z / m) at dampratio 1 kept k and T_r
    # but put 1000 kg of virtual mass on the seat and damped it 10x harder: the nut's preload read 7 % and its
    # breakaway 9 % above the friction law, against 2.6 % and 1.2 % as built; tc0 m_z / m at dampratio sqrt(m / m_z)
    # gave back the damper and the 1000 kg seat rang, preload +12 %.)
    tc0 = max(TIMECONST, float(np.sqrt(RATCHET_T * mass * L_ ** 2 * TIMECONST / (2 * (I_axis + arm)))))
    d0 = float(SOLIMP_JOINT.split()[1])
    if arm_z > 0.0:
        d_seat = 1.0 / (1.0 + (1 - d0) / d0 * m_z / mass)
        tc_seat, dr_seat = tc0 * d0 / d_seat, float(np.sqrt(d_seat / d0))
        solimp_seat = " ".join([f"{d_seat:.6g}"] * 2 + SOLIMP_JOINT.split()[2:])
    else:
        d_seat, tc_seat, dr_seat, solimp_seat = d0, tc0, 1.0, SOLIMP_JOINT
    k_seat = mass / ((1 - d0) * tc0 ** 2)
    seat_c = {"timeconst_s": tc_seat, "dampratio": dr_seat, "solimp": solimp_seat, "k_N_per_m": k_seat,
              "c_N_s_per_m": 2 * mass / ((1 - d0) * tc0), "virtual_mass_kg": m_z * d_seat / (1 - d_seat),
              "N_per_deg": k_seat * L_ * np.pi / 180,
              "T_ratchet_s": 2 * (I_axis + arm) * tc0 ** 2 / (mass * L_ ** 2 * TIMECONST),
              "note": "k = m / ((1 - d) tc^2) and c = 2 m / ((1 - d) tc) on the part's own mass m (the slide's limits "
                      "keep them with its armature, see virtual_mass_kg): the hook's seat load is k x penetration; a "
                      "held stall torque T raises it by ~ (T - L F) / (L T_ratchet) N/s (soft-friction creep)"}
    fp = friction_params(kind, m, pp, mass)
    fr = fp["friction"]
    lead = m["lead_mm"] * MM
    rise_max = m["disengage_rise_mm"] * MM
    jn = {"slide": f"{nm['moving_role']}_rise", "hinge": f"{nm['moving_role']}_turn",
          "equality": f"{nm['moving_role']}_helix"}
    ET.SubElement(mb, "joint", name=jn["slide"], type="slide", pos=mjcf.fmt(p_axis), axis=mjcf.fmt(n_body),
                  range=f"0 {rise_max:.7g}", armature=f"{arm_z:.4g}", damping="0", solimplimit=solimp_seat,
                  solreflimit=f"{tc_seat:.6g} {dr_seat:.6g}" if arm_z > 0.0 else f"{tc_seat:.4g} 1")
    ET.SubElement(mb, "joint", name=jn["hinge"], type="hinge", pos=mjcf.fmt(p_axis), axis=mjcf.fmt(n_body),
                  limited="false", armature=f"{arm:.4g}", damping=f"{fr['damping_Nms']:g}",
                  frictionloss=f"{fr['file_frictionloss_Nm']:.4g}", solimplimit=SOLIMP_JOINT,
                  solreflimit=f"{TIMECONST:g} 1")
    m_vis, m_col = _asset_meshes(model, kit, ma, mp, here, report)
    mjcf.visual_geom(mb, f"{mp.name}_visual", m_vis, mp.rgb, pos=-o_m)
    mu_m = float(ma.setting(mp.name, "mu", kit.sim_defaults, 0.5))
    for i, c in enumerate(m_col):
        mjcf.collision_geom(mb, f"{mp.name}_c{i:02d}", mu_m, mesh=c, pos=-o_m)
    ET.SubElement(model.equality, "joint", name=jn["equality"], joint1=jn["hinge"], joint2=jn["slide"],
                  polycoef=f"0 {2 * np.pi / lead:.9g} 0 0 0", solimp=SOLIMP_JOINT, solref=f"{TIMECONST:g} 1")
    model.exclude(nm["static_role"], nm["moving_role"])
    model.write(here / nm["file"])
    turns = m["disengage_turns"]
    flags = []
    if kind == "cap" and choice["asset"] == "bottle-1" and choice["t"].startswith("3 "):
        flags.append(f"kit export error: bottle-1 '3 revolutions' files carry the 2.5-revolution lead "
                     f"({m['lead_mm']:.3f} mm/turn, ContactBench _kit_thread); modelled as the files are: "
                     f"{turns:.2f} turns to disengage, not 3")
    if kind == "screw":
        flags.append(f"ContactBench's screw model engages the thread {CB_SCREW['UNENGAGED_RISE_mm']} mm "
                     f"({CB_SCREW['UNENGAGED_RISE_mm'] / CB_SCREW['PITCH_mm']:.2f} turns) above the seat (screw tip "
                     f"resting on the nut, 'a stated simplification'); on the CAD the full-depth threads overlap "
                     f"{m['disengage_rise_mm']:.2f} mm ({turns:.2f} turns): modelled as the CAD")
    label = m.get("label_revs")
    thread = {"lead_mm": m["lead_mm"], "lead_moving_part_mm": m["lead_moving_mm"], "hand": m["hand"],
              "L_m_per_rad": lead / (2 * np.pi), "disengage_turns": turns, "disengage_deg": 360.0 * turns,
              "disengage_rise_mm": m["disengage_rise_mm"], "label_revs": label,
              "label_meaning": ("revolutions to tighten (the thread's engaged length / lead)" if kind in ("cap", "bulb")
                                else "revolutions of thread on the bolt / screw (not the pair's turns)"),
              "ext_thread_turns": m.get("ext_thread_turns"), "take_up_deg": m["take_up_deg"],
              "axial_play_mm": m["gap_below_mm"] + m["gap_above_mm"], "radial_clearance_mm": m["radial_clearance_mm"],
              "flank_angle_deg": m["flank_angle_deg"], "r_m_mm": m["r_m_mm"], "thread_depth_mm": m["thread_depth_mm"],
              "lift_off_turns": {"tight": m["lift_off_turns_tight"], "nominal": m["lift_off_turns_nominal"],
                                 "support": m["lift_off_turns_support"]},
              "loosen_turns_under_gravity": m["loosen_turns_gravity"],
              "seat": {"static_z_mm": m["seat_static_z_mm"], "export_interference_mm": m["seat_lift_mm"]
                       if kind in ("cap", "bulb") else 0.0, "r_eff_mm": m["seat_r_eff_mm"],
                       "r_range_mm": [m["seat_r_min_mm"], m["seat_r_max_mm"]], "area_mm2": m["seat_area_mm2"]},
              "seat_yaw_deg": m["seat_yaw_deg"], "tight_yaw_deg": m["tight_yaw_deg"]}
    entry = {"file": nm["file"], "kind": kind, "static": {"asset": nm["static_asset"], "variant": nm["static_variant"],
                                                          "parts": [p.name for _a, p, _T in pp["static"]]},
             "moving": {"asset": ma.key, "part": mp.name, "choice": choice}, "bodies": {
                 nm["static_role"]: {"body": nm["static_role"], "fixed": True, "mass": s_mass, "origin": O.tolist(),
                                     "inertia_diag": s_inertia["inertia_diag"]},
                 nm["moving_role"]: {"body": nm["moving_role"], "fixed": False, "mass": mass,
                                     "frame": "the moving part's rigid file body frame (AABB centre of its CAD)",
                                     "seated_pos": B[:3, 3].tolist(), "seated_quat": _quat(B[:3, :3]),
                                     "inertia_diag": m_inertia["inertia_diag"], "I_axis": I_axis}},
             "joints": jn, "thread": thread, "friction": fr,
             "conditioning": {"hinge_armature": arm, "I_min": I_MIN, "slide_armature": arm_z, "M_min": M_MIN.get(kind, 0.0),
                              "solimp": SOLIMP_JOINT, "timeconst": TIMECONST,
                              "seat": seat_c,
                              "equality": "hinge-first (joint1 = hinge): Genesis regularises with the dofs' "
                                          "invweights, ignoring the polycoef slope"},
             "provenance": {**fp["provenance"],
                            "lead_mm": "helical self-consistency fit on the static part's CAD (ContactBench thread_lead)",
                            "hand": "a quarter turn counter-clockwise lifts the thread by +lead/4 (residuals)",
                            "disengage_turns": f"CAD: rise until the threaded zones at >= {G.DISENGAGE_DEPTH:.0%} "
                                               "radial overlap no longer overlap (radius envelopes), / lead",
                            "seated pose": "CAD: seat faces touching (exports backed off their 0.577 mm "
                                           "interference), ridges centred in the play",
                            "take_up_deg": "CAD: axial gaps below/above the moving ridges at the mean thread radius"},
             "contactbench": ({"turns_in_sim": CB_THREAD["TURNS_SIM"], "engaged_len_mm": CB_THREAD["ENGAGED_LEN_mm"],
                               "play_mm": {"2": CB_THREAD["PLAY_2REV_mm"], "4": CB_THREAD["PLAY_4REV_mm"]}}
                              if kind in ("cap", "bulb") else ({k: v for k, v in CB_SCREW.items()}
                                                               if kind == "screw" else {"NUT_MU": G.NUT_MU,
                                                                                        "LEAD_mm": 2.333})),
             "flags": flags}
    return nm["static_asset"], nm["static_variant"], nm["key"], _native(entry)


def _native(x):
    """JSON-native copy (numpy scalars and arrays to Python)."""
    if isinstance(x, dict):
        return {str(k): _native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_native(v) for v in x]
    if isinstance(x, np.ndarray):
        return _native(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def _tr(t) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = t
    return T


def _rz(a: float) -> np.ndarray:
    T = np.eye(4)
    c, s = np.cos(a), np.sin(a)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


# ── the run-time hook ───────────────────────────────────────────────────────────────────────────────────────────────
# The run-time part (the friction hook and set_turns) lives in dexsuite/utils/contactbench.py, so that tasks
# do not import from scripts/; re-exported here for the probes and tests.
from dexsuite.utils.contactbench import ThreadFriction, set_turns  # noqa: E402,F401


# ── CLI ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def _job(args):
    kind, choice = args
    from ..kit import load_kit

    return build_pair(load_kit(), kind, choice)


def merge_installed(kit, built: list[tuple[str, str, str, dict]]) -> None:
    """Add the ``installed`` tables to the static variants' manifest entries (under build.py's lock)."""
    from .. import build

    with open(build.OUT / ".manifest.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mpath = build.OUT / "manifest.json"
        manifest = json.loads(mpath.read_text())
        touched = {}
        for skey, svar, key, entry in built:
            a = touched.setdefault(skey, manifest["assets"][skey])
            v = a["variants"][svar]
            v.setdefault("installed", {})[key] = entry
        for a in touched.values():
            for v in a["variants"].values():
                if "installed" in v:
                    v["installed"] = dict(sorted(v["installed"].items()))
        # _merge re-stamps the kit commit with `git rev-parse`; keep the stamp the rigid build wrote instead
        commit = manifest.get("source", {}).get("commit")
        real = build.git_commit
        build.git_commit = lambda _path: commit
        try:
            build._merge(kit, touched, {})
        finally:
            build.git_commit = real


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default="", help="comma-separated pair kinds: cap,bulb,nut,nut_block,screw")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    from ..kit import load_kit

    kit = load_kit()
    todo = [(k, c) for k, c in G.pairs() if not a.only or k in a.only.split(",")]
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        built = list(ex.map(_job, todo))
    merge_installed(kit, built)
    for skey, svar, key, e in built:
        print(f"{asset_slug(skey)}/{e['file']}: lead {e['thread']['lead_mm']:.3f} mm, "
              f"{e['thread']['disengage_turns']:.3f} turns (label {e['thread']['label_revs']}), "
              f"armature {e['conditioning']['hinge_armature']:.2g} / {e['conditioning']['slide_armature']:.2g} kg"
              + (f"  FLAG {e['flags']}" if e["flags"] else ""))


if __name__ == "__main__":
    main()
