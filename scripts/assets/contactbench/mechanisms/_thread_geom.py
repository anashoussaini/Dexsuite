"""CAD measurements of the kit's threaded pairs (``mechanisms/thread.py``): leads, thread form, seats, disengagement.

Every pair is measured in its PAIR FRAME: the static part's CAD frame (metres, z up), the thread axis vertical through
``axis_xy``; the moving part placed on it as the kit (or ContactBench's task code) assembles it.  Measurements are
taken in the AXIS FRAME (the pair frame shifted so the axis is the z axis).

    cap    bottle-N bottle (static, external neck thread) and its cap (internal): CAD frames, exported screwed
           together 0.577 mm past the seat (ContactBench ``_kit_thread.measure_pair``)
    bulb   lightbulb-slot (static, internal) and a light bulb (external): CAD frames, exported screwed together
    nut    the toy assembly block with a bolt's hex head captive in its pocket at CAD x = -25 mm (ContactBench's
           ``bodies_kit/bolt_block``: tasks 17, 18, 20) and the nut on its shaft, seat = the block's top face
    screw  the toy assembly block with the nut captive in its pocket at CAD x = +25 mm, pushed up to the pocket
           ceiling (ContactBench ``_screwdriver_kit``: tasks 13-16) and the screw in the hole, seat = the head on the
           block's top face

The helper functions ``thread_lead``, ``_rays_z``, ``outer_profile`` and ``ring_radii`` follow ContactBench's
``force_bench.appendix_tasks._kit_thread`` (MIT, Copyright (c) 2026 Yixuan Wang): helical self-consistency for the
lead, ray casts for the seat faces.  Added here: the handedness test (a quarter turn must lift by +lead/4 for a
right-hand thread), the axial play and flank angle from axial sections, the seat faces' friction radius, the
disengagement rise (radius envelopes) and the mating thread phase of pairs that the kit does not export assembled.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import trimesh

MM = 1e-3
#: +x (bolt / screw CAD axis, head at +x) -> -z (head down) and -> +z (head up); proper rotations, rows = new axes
R_X_TO_MINUS_Z = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
R_X_TO_PLUS_Z = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
BLOCK_TOP_MM = 20.0                 # toy block top face (CAD z), the nut's and the screw head's seat
BLOCK_POCKET_CEIL_MM = 7.475        # hex pocket ceiling (ContactBench _screwdriver_kit NUT_CEIL_CAD, measured)
BOLT_AXIS_MM = (-25.0, 0.0)         # ContactBench _nut_table_scene BOLT_AXIS_KIT
SCREW_AXIS_MM = (25.0, 0.0)         # ContactBench _screwdriver_kit HOLE_CAD
BOLT_HEAD_BOTTOM_MM = 0.5           # the bolt head stands on the pocket floor (block bottom face, CAD z 0.5)
SCREW_HEAD_X_MM = 6.0               # screw CAD: head underside at x = 6.0 mm (ContactBench SCREW_HEAD_X)
BOLT_HEAD_X_MM = (8.0, 15.0)        # bolt CAD: head from its face (thread side) to its underside
NUT_MU = 0.30                       # ContactBench _nut_table_scene NUT_MU (kit nut on the bolt)
SCREW_MU_EFF = 0.35                 # ContactBench _screwdriver_table MU_RUN comment: r_m 4.3 mm x mu_eff 0.35
CACHE = Path(os.environ.get("CONTACTBENCH_CACHE", Path.home() / ".cache" / "dexsuite" / "contactbench")) / "thread"
VERSION = 6
DISENGAGE_DEPTH = 0.9               # fraction of the full radial ridge overlap that counts as engaged thread


# ── ContactBench's helpers (ported) ───────────────────────────────────────────────────────────────────────────────
def _rays_z(tm: trimesh.Trimesh, r: float, up: bool, y: float = 0.31 * MM) -> list[float]:
    """z of every surface a vertical ray at radius r meets (axis frame, metres), nearest first."""
    z0 = tm.bounds[0][2] - 0.1 if up else tm.bounds[1][2] + 0.1
    o = np.array([[r, y, z0]])
    d = np.array([[0.0, 0.0, 1.0 if up else -1.0]])
    loc, _, _ = tm.ray.intersects_location(o, d)
    return sorted(loc[:, 2].tolist(), reverse=not up) if len(loc) else []


def outer_profile(tm: trimesh.Trimesh, z0: float, z1: float, dz: float = 0.0005) -> np.ndarray:
    """(z, max radius) of the part's sections between z0 and z1."""
    zs = np.arange(z0, z1, dz)
    lines = trimesh.intersections.mesh_multiplane(tm, [0, 0, 0], [0, 0, 1], zs)[0]
    out = []
    for z, seg in zip(zs, lines):
        if len(seg):
            out.append((z, float(np.hypot(seg[..., 0], seg[..., 1]).max())))
    return np.array(out)


def ring_radii(tm: trimesh.Trimesh, z: float) -> tuple[float, float]:
    """(min, max) radius of the outermost section loop at height z: an external thread's root and crest."""
    sec = tm.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    loops = [np.hypot(*np.asarray(e)[:, :2].T) for e in sec.discrete]
    r = max(loops, key=lambda a: a.mean())
    return float(r.min()), float(r.max())


def _thread_query(tm, z0, z1, r_win, guess):
    v = np.asarray(tm.vertices)
    r = np.hypot(v[:, 0], v[:, 1])
    sel = v[(v[:, 2] > z0) & (v[:, 2] < z1) & (r > r_win[0]) & (r < r_win[1])]
    sel = sel[np.random.RandomState(0).choice(len(sel), min(250, len(sel)), replace=False)]
    fz = v[tm.faces][:, :, 2]
    fr = np.hypot(v[tm.faces][:, :, 0], v[tm.faces][:, :, 1])
    keep = ((fz > z0 - 1 * MM - 0.5 * guess).all(1) & (fz < z1 + 0.5 * guess + 1 * MM).all(1)
            & (fr > r_win[0] - 1 * MM).all(1) & (fr < r_win[1] + 1 * MM).all(1))
    return sel, trimesh.proximity.ProximityQuery(trimesh.Trimesh(v, tm.faces[keep], process=False))


def _mismatch(pq, sel, lead, phi):
    c, s = np.cos(phi), np.sin(phi)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return float(pq.on_surface(sel @ R.T + [0.0, 0.0, lead * phi / (2 * np.pi)])[1].mean())


def thread_lead(tm, z0, z1, r_win, guess) -> tuple[float, float]:
    """Lead (m/turn) of a single-start thread by HELICAL SELF-CONSISTENCY (ContactBench): the thread's vertices
    rotated half a turn and lifted by lead/2 land back on the surface; returns (lead, residual)."""
    sel, pq = _thread_query(tm, z0, z1, r_win, guess)
    best = guess
    for span, step in ((0.25, 0.02), (0.02, 0.002), (0.002, 0.0002)):
        cands = best * (1.0 + np.arange(-span, span + 1e-12, step))
        best = float(min(cands, key=lambda ld: _mismatch(pq, sel, ld, np.pi)))
    return best, _mismatch(pq, sel, best, np.pi)


def handedness(tm, z0, z1, r_win, lead) -> dict:
    """A quarter turn counter-clockwise (seen from +z) lifts a right-hand thread by +lead/4: residuals of both."""
    sel, pq = _thread_query(tm, z0, z1, r_win, lead)
    rh, lh = _mismatch(pq, sel, lead, 0.5 * np.pi), _mismatch(pq, sel, -lead, 0.5 * np.pi)
    return {"hand": "right" if rh < lh else "left", "residual_right_mm": rh / MM, "residual_left_mm": lh / MM}


# ── sections and envelopes ─────────────────────────────────────────────────────────────────────────────────────────
def material_z(tm: trimesh.Trimesh, r: float, phi: float = 0.0) -> np.ndarray:
    """Material intervals [[z_in, z_out], ...] along the vertical line at radius r, azimuth phi (axis frame)."""
    for dphi in (0.0, 1e-3, -1.7e-3, 2.9e-3):
        x, y = r * np.cos(phi + dphi), r * np.sin(phi + dphi)
        loc, _, _ = tm.ray.intersects_location(np.array([[x, y, tm.bounds[0][2] - 0.01]]), np.array([[0.0, 0.0, 1.0]]))
        zs = np.sort(loc[:, 2]) if len(loc) else np.zeros(0)
        if len(zs):
            zs = zs[np.r_[True, np.diff(zs) > 1e-8]]
        if len(zs) % 2 == 0:
            return zs.reshape(-1, 2)
    raise ValueError(f"odd ray hit count at r {r / MM:.3f} mm")


def envelope(tm: trimesh.Trimesh, zs: np.ndarray, band: tuple[float, float], inner: bool) -> np.ndarray:
    """Per height: the smallest (``inner``) or largest radius of the part's section inside the radial ``band``
    (NaN where the section has no material in the band)."""
    lines = trimesh.intersections.mesh_multiplane(tm, [0, 0, 0], [0, 0, 1], zs)[0]
    out = np.full(len(zs), np.nan)
    for k, seg in enumerate(lines):
        if not len(seg):
            continue
        seg = np.asarray(seg).reshape(-1, 2, 2)
        r = np.hypot(seg[..., 0], seg[..., 1])
        # densify each segment (a chord's middle can be closer to the axis than its ends)
        t = np.linspace(0.0, 1.0, 5)[None, :, None]
        p = seg[:, :1, :] * (1 - t) + seg[:, 1:, :] * t
        r = np.hypot(p[..., 0], p[..., 1]).ravel()
        r = r[(r >= band[0]) & (r <= band[1])]
        if len(r):
            out[k] = r.min() if inner else r.max()
    return out


def ridges(tm: trimesh.Trimesh, r: float, z0: float, z1: float) -> np.ndarray:
    """Material intervals of the line (r, phi = 0) that lie inside [z0, z1] (one per thread ridge)."""
    iv = material_z(tm, r)
    return iv[(iv[:, 0] >= z0) & (iv[:, 1] <= z1)]


def seat_face(tm: trimesh.Trimesh, z: float, up: bool, r_lo: float, r_hi: float, tol: float = 0.05 * MM) -> dict:
    """Area-weighted friction radius of a flat seat face: the faces facing +z (``up``) or -z at height z with
    centroids between r_lo and r_hi; uniform pressure gives a friction torque mu F r_eff with r_eff = mean r."""
    n = tm.face_normals[:, 2]
    c = tm.triangles_center
    rc = np.hypot(c[:, 0], c[:, 1])
    sel = ((n > 0.99) if up else (n < -0.99)) & (np.abs(c[:, 2] - z) < tol) & (rc >= r_lo) & (rc <= r_hi)
    if not sel.any():
        raise ValueError(f"no seat face at z {z / MM:.3f} mm, r {r_lo / MM:.2f}..{r_hi / MM:.2f} mm")
    sub = trimesh.Trimesh(tm.vertices, tm.faces[sel], process=False)
    pts, _ = trimesh.sample.sample_surface(sub, 20000, seed=0)
    rr = np.hypot(pts[:, 0], pts[:, 1])
    rr = rr[(rr >= r_lo) & (rr <= r_hi)]
    return {"z": float(z), "r_eff": float(rr.mean()), "r_min": float(rr.min()), "r_max": float(rr.max()),
            "area_mm2": float(tm.area_faces[sel].sum() / MM ** 2)}


# ── pairs ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def _T(R=None, t=(0.0, 0.0, 0.0), yaw: float = 0.0) -> np.ndarray:
    """4x4: rotate by R, then by yaw about z, then translate by t."""
    T = np.eye(4)
    Ry = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])[:3, :3]
    T[:3, :3] = Ry @ (np.eye(3) if R is None else np.asarray(R))
    T[:3, 3] = t
    return T


def _moved(part, T) -> trimesh.Trimesh:
    m = part.mesh()
    m.apply_transform(T)
    return m


def _hex_phase(tm: trimesh.Trimesh, z: float, center) -> float:
    """Azimuth (rad, mod 60 deg) of a hex corner of the loop around ``center`` in the section at height z."""
    sec = tm.section(plane_origin=[center[0], center[1], z], plane_normal=[0, 0, 1])
    best = None
    for e in sec.discrete:
        e = np.asarray(e)[:, :2] - np.asarray(center)[:2]
        r = np.hypot(e[:, 0], e[:, 1])
        if r.max() < 12 * MM and (best is None or r.max() > best[0]):
            best = (r.max(), e[np.argmax(r)])
    if best is None:
        raise ValueError("no hex loop")
    return float(np.arctan2(best[1][1], best[1][0]) % (np.pi / 3))


def pair_parts(kit, kind: str, choice: dict) -> dict:
    """The pair's parts with their 4x4 transforms into the pair frame (moving part at its CAD / assembly pose,
    before the seat and phase corrections), the axis, the thread roles and friction."""
    if kind == "cap":
        a = kit[choice["asset"]]
        ch = {"Amount of rotation to tighten": choice["t"]}
        parts = a.parts(ch)
        bottle = next(p for p in parts if p.name.startswith("bottle_"))
        cap = next(p for p in parts if p.name.startswith("cap_"))
        return dict(kind=kind, static=[(a, bottle, np.eye(4))], thread_static=(a, bottle, np.eye(4)),
                    moving=(a, cap, np.eye(4)), axis_xy=(0.0, 0.0), moving_internal=True,
                    mu=float(a.setting(cap.name, "mu", kit.sim_defaults, 0.5)), revs=_revs(choice["t"]), file_T=np.eye(4))
    if kind == "bulb":
        b, s = kit[choice["asset"]], kit["lightbulb-slot"]
        bulb = b.parts({"Lightbulb geometry": choice["d"], "Amount of rotation to tighten": choice["t"]})[0]
        slot = s.parts({"Amount of rotation to tighten": choice["t"]})[0]
        return dict(kind=kind, static=[(s, slot, np.eye(4))], thread_static=(s, slot, np.eye(4)),
                    moving=(b, bulb, np.eye(4)), axis_xy=(0.0, 0.0), moving_internal=False,
                    mu=float(s.setting(slot.name, "mu", kit.sim_defaults, 0.5)), revs=_revs(choice["t"]), file_T=np.eye(4))
    if kind == "nut":
        # the bolt on its own, upright on its head (CAD +x -> -z, head underside at z 0); the nut seats on the head
        bo, nu = kit["bolt"], kit["nut"]
        bolt = bo.parts({"Bolt length": choice["l"]})[0]
        nut = nu.parts()[0]
        Tb = _T(R_X_TO_MINUS_Z, (0.0, 0.0, BOLT_HEAD_X_MM[1] * MM))
        return dict(kind=kind, static=[(bo, bolt, Tb)], thread_static=(bo, bolt, Tb), moving=(nu, nut, np.eye(4)),
                    axis_xy=(0.0, 0.0), moving_internal=True, mu=NUT_MU, revs=_revs(choice["l"]), file_T=Tb)
    blk = kit["toy-assembly-block"]
    halves = blk.parts()
    if kind == "nut_block":
        bo, nu = kit["bolt"], kit["nut"]
        bolt = bo.parts({"Bolt length": choice["l"]})[0]
        nut = nu.parts()[0]
        ax = np.array(BOLT_AXIS_MM) * MM
        bottom = next(p for p in halves if p.name.endswith("bottom")).mesh()
        pocket = _hex_phase(bottom, 4.0 * MM, ax)
        # bolt head corners lie on its CAD +-y, which R_X_TO_MINUS_Z keeps on +-y (90 deg): turn them onto the pocket's
        Tb = _T(R_X_TO_MINUS_Z, (ax[0], ax[1], (BOLT_HEAD_BOTTOM_MM + 15.0) * MM), yaw=pocket - np.pi / 2)
        return dict(kind=kind, static=[(blk, p, np.eye(4)) for p in halves] + [(bo, bolt, Tb)],
                    thread_static=(bo, bolt, Tb), moving=(nu, nut, _T(t=(ax[0], ax[1], 0.0))), axis_xy=tuple(ax),
                    moving_internal=True, mu=NUT_MU, pocket_phase=pocket, revs=None, label_revs=_revs(choice["l"]),
                    file_T=np.eye(4))
    if kind == "screw":
        sc, nu = kit["screw"], kit["nut"]
        screw = sc.parts({"Screw length": choice["l"]})[0]
        nut = nu.parts()[0]
        ax = np.array(SCREW_AXIS_MM) * MM
        bottom = next(p for p in halves if p.name.endswith("bottom")).mesh()
        pocket = _hex_phase(bottom, 4.0 * MM, ax)
        nut_m = nut.mesh()
        dz = BLOCK_POCKET_CEIL_MM * MM - nut_m.bounds[1][2]
        # nut corners on its CAD +-x (phase 0): turn them onto the pocket's
        Tn = _T(t=(ax[0], ax[1], dz), yaw=pocket)
        Ts = _T(R_X_TO_PLUS_Z, (ax[0], ax[1], (BLOCK_TOP_MM - SCREW_HEAD_X_MM) * MM))
        return dict(kind=kind, static=[(blk, p, np.eye(4)) for p in halves] + [(nu, nut, Tn)],
                    thread_static=(nu, nut, Tn), moving=(sc, screw, Ts), axis_xy=tuple(ax), moving_internal=False,
                    mu=SCREW_MU_EFF, pocket_phase=pocket, revs=None, label_revs=_revs(choice["l"]), file_T=np.eye(4))
    raise KeyError(kind)


def _revs(label: str) -> float | None:
    try:
        return float(label.split()[0])
    except ValueError:
        return None


def _axis_frame(T, axis_xy) -> np.ndarray:
    S = np.eye(4)
    S[:2, 3] = -np.asarray(axis_xy)
    return S @ T


def measure(kit, kind: str, choice: dict) -> dict:
    """All the pair's measurements (lengths in mm, angles in deg); cached by the parts' SHA-256."""
    pp = pair_parts(kit, kind, choice)
    key = hashlib.sha256(json.dumps({"v": VERSION, "depth": DISENGAGE_DEPTH, "kind": kind, "choice": choice,
                                     "sha": [p.sha256 for _, p, _ in pp["static"]] + [pp["moving"][1].sha256]},
                                    sort_keys=True).encode()).hexdigest()[:20]
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    out = _measure(pp)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def _measure(pp: dict) -> dict:
    kind, ax = pp["kind"], pp["axis_xy"]
    _, sp, sT = pp["thread_static"]
    _, mp, mT = pp["moving"]
    fx = _moved(sp, _axis_frame(sT, ax))                 # static threaded part, axis frame
    fr = _moved(mp, _axis_frame(mT, ax))                 # moving part at its assembly pose, axis frame
    others = [_moved(p, _axis_frame(T, ax)) for _, p, T in pp["static"] if p is not sp]
    m: dict = {"kind": kind, "static_part": sp.name, "moving_part": mp.name, "axis_xy_mm": [v / MM for v in ax],
               "notes": []}
    revs = pp.get("revs")
    guess = (9.33 * MM / revs) if (revs and kind in ("cap", "bulb")) else 2.333 * MM
    if kind == "cap":
        top = float(fx.bounds[1][2])
        sec = fx.section(plane_origin=[0, 0, top - 1.0 * MM], plane_normal=[0, 0, 1])
        rs = sorted(float(np.hypot(*np.asarray(e)[:, :2].T).min()) for e in sec.discrete)
        bore, root = rs[0], rs[1]
        r_lip = 0.5 * (bore + root)
        seat_s = _rays_z(fx, r_lip, up=False)[0]           # bottle lip
        seat_m = _rays_z(fr, r_lip, up=True)[0]            # cap ceiling
        prof = outer_profile(fx, top - 12 * MM, top, 0.0001)
        full = prof[prof[:, 1] > root + 0.9 * MM]
        ext_crest, ext_root = float(full[:, 1].max()), root
        zt = (float(full[0, 0]), float(full[-1, 0]))
        lead_s, res_s = thread_lead(fx, zt[0] + 0.8 * MM, zt[1] - 2.8 * MM, (root + 0.1 * MM, root + 1.15 * MM), guess)
        hand = handedness(fx, zt[0] + 0.8 * MM, zt[1] - 2.8 * MM, (root + 0.1 * MM, root + 1.15 * MM), lead_s)
        band_i = (root - 0.2 * MM, ext_crest + 0.8 * MM)
        zs_m = np.arange(fr.bounds[0][2], seat_m - 0.2 * MM, 0.05 * MM)
        env_m = envelope(fr, zs_m, band_i, inner=True)
        int_crest = float(np.nanmin(env_m))
        sec_m = fr.section(plane_origin=[0, 0, 0.5 * (zs_m[0] + zs_m[-1])], plane_normal=[0, 0, 1])
        int_root = min(float(np.hypot(*np.asarray(e)[:, :2].T).max()) for e in sec_m.discrete)
        zi = zs_m[env_m < int_crest + 0.3 * MM]
        lead_m, res_m = thread_lead(fr, zi.min() + 0.8 * MM, zi.max() - 2.0 * MM,
                                    (int_crest + 0.05 * MM, int_root - 0.1 * MM), lead_s)
        seat = seat_face(fx, seat_s, True, bore - 0.3 * MM, root + 0.3 * MM)
        seat_r_band = (bore - 0.3 * MM, root - 0.15 * MM)
    elif kind == "bulb":
        seat_s = _rays_z(fx, 4 * MM, up=False)[0]          # slot floor
        seat_m = _rays_z(fr, 4 * MM, up=True)[0]           # bulb tip face
        prof = outer_profile(fr, -0.5 * MM, 12.5 * MM, 0.0001)
        full = prof[prof[:, 1] > 13.4 * MM]
        zt_m = (float(full[0, 0]), float(full[-1, 0]))
        ext_root, ext_crest = ring_radii(fr, 0.5 * (zt_m[0] + zt_m[1]))
        lead_m, res_m = thread_lead(fr, zt_m[0] + 0.8 * MM, zt_m[1] - 2.8 * MM, (12.6 * MM, 13.65 * MM), guess)
        hand = handedness(fr, zt_m[0] + 0.8 * MM, zt_m[1] - 2.8 * MM, (12.6 * MM, 13.65 * MM), lead_m)
        band_i = (ext_root - 0.2 * MM, ext_crest + 0.8 * MM)
        zs_s = np.arange(seat_s + 0.2 * MM, fx.bounds[1][2], 0.05 * MM)
        env_s = envelope(fx, zs_s, band_i, inner=True)
        int_crest = float(np.nanmin(env_s))
        zi = zs_s[env_s < int_crest + 0.3 * MM]
        sec_s = fx.section(plane_origin=[0, 0, 0.5 * (zi.min() + zi.max())], plane_normal=[0, 0, 1])
        int_root = min((float(np.hypot(*np.asarray(e)[:, :2].T).max()) for e in sec_s.discrete
                        if np.hypot(*np.asarray(e)[:, :2].T).max() > int_crest + 0.5 * MM), default=np.nan)
        lead_s, res_s = thread_lead(fx, zi.min() + 0.8 * MM, zi.max() - 2.0 * MM,
                                    (int_crest + 0.05 * MM, int_root - 0.1 * MM), lead_m)
        tip = seat_face(fr, seat_m, False, 0.0, 12.0 * MM)
        seat = tip
        seat_r_band = (0.0, 10.5 * MM)
    else:
        # nut on the bolt / screw in the captive nut: external = bolt / screw, internal = nut
        ext, intl = (fr, fx) if kind == "screw" else (fx, fr)
        zr = (ext.bounds[0][2], ext.bounds[1][2])
        prof = outer_profile(ext, zr[0] + 0.1 * MM, zr[1] - 0.1 * MM, 0.0001)
        ext_crest = float(np.median(prof[(prof[:, 1] > 4.5 * MM) & (prof[:, 1] < 5.5 * MM), 1]))
        zt = prof[np.abs(prof[:, 1] - ext_crest) < 0.03 * MM, 0]
        # the thread is where the section is not round (crest and root at one height)
        thr = []
        for z in np.arange(zt.min(), zt.max(), 0.25 * MM):
            lo, hi = ring_radii(ext, z)
            if hi - lo > 0.8 * MM and hi < 5.5 * MM:
                thr.append((z, lo))
        thr = np.array(thr)
        zt = (float(thr[:, 0].min()), float(thr[:, 0].max()))
        ext_root = float(np.median(thr[:, 1]))
        m["ext_thread_length_mm"] = (zt[1] - zt[0]) / MM
        win = (ext_root + 0.1 * MM, ext_crest - 0.05 * MM)
        lead_e, res_e = thread_lead(ext, zt[0] + 0.8 * MM, zt[1] - 0.8 * MM, win, guess)
        hand = handedness(ext, zt[0] + 0.8 * MM, zt[1] - 0.8 * MM, win, lead_e)
        band_i = (ext_root - 0.2 * MM, ext_crest + 0.8 * MM)
        zs_i = np.arange(intl.bounds[0][2] + 0.02 * MM, intl.bounds[1][2] - 0.02 * MM, 0.05 * MM)
        env_i = envelope(intl, zs_i, band_i, inner=True)
        int_crest = float(np.nanmin(env_i))
        zi = zs_i[env_i < int_crest + 0.3 * MM]
        int_root = float(np.nanmax(env_i))
        lead_i, res_i = thread_lead(intl, zi.min() + 0.5 * MM, zi.max() - 0.5 * MM,
                                    (int_crest + 0.05 * MM, int_root - 0.1 * MM), lead_e)
        if kind in ("nut", "nut_block"):
            lead_s, res_s, lead_m, res_m = lead_e, res_e, lead_i, res_i
            seat_m = _rays_z(fr, 6.5 * MM, up=True)[0]      # nut bottom face
            if kind == "nut":                                # the bolt head's face
                seat_s = _rays_z(fx, 6.5 * MM, up=False)[0]
                r_hi = seat_face(fx, seat_s, True, 4.5 * MM, 9.0 * MM)["r_max"]
            else:                                            # the block's top face
                seat_s, r_hi = BLOCK_TOP_MM * MM, 9.0 * MM
            seat = seat_face(fr, seat_m, False, 5.25 * MM, r_hi)
            seat_r_band = (5.25 * MM, r_hi)
        else:
            lead_s, res_s, lead_m, res_m = lead_i, res_i, lead_e, res_e
            head = _rays_z(fr, 6.5 * MM, up=True)
            seat_m = min(z for z in head if z > 15 * MM)     # screw head underside
            seat_s = BLOCK_TOP_MM * MM
            seat = seat_face(fr, seat_m, False, 5.25 * MM, 7.6 * MM)
            seat_r_band = (5.25 * MM, 7.6 * MM)
    lead = lead_s
    if "ext_thread_length_mm" in m:
        m["ext_thread_turns"] = m["ext_thread_length_mm"] * MM / lead
    m.update(lead_static_mm=lead_s / MM, lead_moving_mm=lead_m / MM, lead_residual_static_um=res_s / MM * 1e3,
             lead_residual_moving_um=res_m / MM * 1e3, lead_mm=lead / MM, **hand,
             ext_root_mm=ext_root / MM, ext_crest_mm=ext_crest / MM, int_crest_mm=int_crest / MM,
             int_root_mm=int_root / MM, radial_clearance_mm=(int_crest - ext_root) / MM,
             radial_overlap_mm=(ext_crest - int_crest) / MM, r_m_mm=0.5 * (ext_crest + int_crest) / MM,
             thread_depth_mm=(ext_crest - ext_root) / MM)
    if abs(lead_m - lead_s) > 0.005 * lead_s:
        m["notes"].append(f"static and moving leads differ: {lead_s / MM:.4f} vs {lead_m / MM:.4f} mm/turn")
    # seat: how far the assembly pose is from it (along the helix: the pair's thread shift)
    seat_lift = seat_s - seat_m
    m.update(seat_static_z_mm=seat_s / MM, seat_moving_z_mm=seat_m / MM, seat_lift_mm=seat_lift / MM,
             seat_r_eff_mm=seat["r_eff"] / MM, seat_r_min_mm=seat["r_min"] / MM, seat_r_max_mm=seat["r_max"] / MM,
             seat_area_mm2=seat["area_mm2"], seat_r_band_mm=[v / MM for v in seat_r_band])
    # seated pose: z shift and thread phase of the moving part (yaw about the axis)
    r_mid = 0.5 * (ext_crest + int_crest)
    if kind in ("cap", "bulb"):
        yaw0 = 2 * np.pi * seat_lift / lead          # back up the helix by the export's interference (RH: CCW)
        m["phase_source"] = "kit export, screwed together; moved up the helix by the seat interference"
    else:
        fr0 = _posed(fr, 0.0, seat_lift)
        zlo, zhi = max(fx.bounds[0][2], fr0.bounds[0][2]), min(fx.bounds[1][2], fr0.bounds[1][2])
        zm = ridges(fr0, r_mid, zlo, zhi).mean(1)
        zs = ridges(fx, r_mid, zlo, zhi).mean(1)
        # a moving ridge half a lead from the static ridge at the same azimuth (CCW turn lowers it by L per rad)
        yaw0 = float(((zm[0] - zs[0] - 0.5 * lead) / (lead / (2 * np.pi))) % (2 * np.pi))
        m["phase_source"] = "kit parts not exported assembled: ridges centred in the grooves, then as below"
    # the play: at the seat height the moving part turns freely between its two flank contacts (the take-up);
    # TIGHT = the load flanks touching (moving part's ridges up against the static ridges above them), and the
    # SUPPORT phase (ridges resting on the static ridges below) is where it rides when it is screwed on or off
    gb, ga = _gaps(fx, _posed(fr, yaw0, seat_lift), r_mid, lead)
    Lr = lead / (2 * np.pi)
    yaw = yaw0 - ga / Lr
    yaw_sup = yaw0 + gb / Lr
    m.update(seat_yaw_deg=float(np.degrees(yaw) % 360.0), support_yaw_deg=float(np.degrees(yaw_sup) % 360.0),
             gap_below_mm=gb / MM, gap_above_mm=ga / MM, take_up_turns=(ga + gb) / lead,
             take_up_deg=360.0 * (ga + gb) / lead)
    # the joint has no play: it follows the NOMINAL helix, ridges centred in their grooves (half the take-up from
    # tight); the real part stays within half the play of it, axially, all the way to lift-off
    yaw_mid = 0.5 * (yaw + yaw_sup)
    m.update(tight_yaw_deg=m.pop("seat_yaw_deg"), seat_yaw_deg=float(np.degrees(yaw_mid) % 360.0))
    fr_tight = _posed(fr, yaw, seat_lift)
    fr_sup = _posed(fr, yaw_sup, seat_lift)
    fr_seat = _posed(fr, yaw_mid, seat_lift)
    e_seat, i_seat = (fr_seat, fx) if not pp["moving_internal"] else (fx, fr_seat)
    # play and flank angle (axial sections through both parts at phi = 0, seated)
    rr = np.linspace(int_crest + 0.08 * MM, ext_crest - 0.08 * MM, 7)
    zlo, zhi = max(fx.bounds[0][2], fr_seat.bounds[0][2]), min(fx.bounds[1][2], fr_seat.bounds[1][2])
    w_e, w_i = [], []
    for r in rr:
        ie = ridges(e_seat, r, zlo - 1, zhi + 1)
        ii = _grooves_to_ridges(i_seat, r, zlo - 1, zhi + 1)
        w_e.append(_median_width(ie, lead))
        w_i.append(_median_width(ii, lead))
    w_e, w_i = np.array(w_e), np.array(w_i)
    play = lead - w_e - w_i
    # each flank on its own (one ridge followed across the radii): tan(beta) = axial drift of the flank per unit radius
    zmid = 0.5 * (zlo + zhi)
    lo_e, hi_e = _flank_lines(e_seat, rr, zmid, zlo - 1, zhi + 1)
    lo_i, hi_i = _flank_lines(i_seat, rr, zmid, zlo - 1, zhi + 1)
    ang = lambda y, s: float(np.degrees(np.arctan(s * np.polyfit(rr, y, 1)[0])))
    fl = {"ext_upper": ang(hi_e, -1), "ext_lower": ang(lo_e, 1), "int_upper": ang(hi_i, 1), "int_lower": ang(lo_i, -1)}
    # tightening pulls the moving part onto its seat: the static ridge bears down on the moving ridge, so the load
    # flanks are the moving part's UPPER flank and the static part's LOWER flank; where one of them is square its
    # corner bears on the other's inclined flank, whose normal sets the friction: beta = the larger of the two
    mv, st_ = ("int", "ext") if pp["moving_internal"] else ("ext", "int")
    beta = max(fl[f"{mv}_upper"], fl[f"{st_}_lower"])
    m.update(play_mm=float(np.nanmin(play) / MM), play_deg=float(360.0 * np.nanmin(play) / lead),
             ridge_width_ext_mm=float(np.nanmedian(w_e) / MM), ridge_width_int_mm=float(np.nanmedian(w_i) / MM),
             flank_angles_deg=fl, load_flanks=[f"{mv}_upper", f"{st_}_lower"], flank_angle_deg=float(beta))
    # engaged length and disengagement: radius envelopes of the ridges (moving part shifted up the axis)
    zs = np.arange(min(fx.bounds[0][2], fr_seat.bounds[0][2]), max(fx.bounds[1][2], fr_seat.bounds[1][2]) + 40 * MM,
                   0.02 * MM)
    band = (ext_root - 0.05 * MM, int_root + 0.05 * MM)
    e_env = envelope(e_seat, zs, band, inner=False)
    i_env = envelope(i_seat, zs, band, inner=True)
    if kind in ("nut", "nut_block", "screw"):
        zr_e = _thread_zone(e_seat, zs, ext_root, ext_crest)
        e_env[(zs < zr_e[0] - 1.0 * MM) | (zs > zr_e[1] + 1.0 * MM)] = np.nan
    dz = 0.02 * MM

    def overlap(k: int) -> np.ndarray:
        if pp["moving_internal"]:
            mov = np.full_like(i_env, np.nan)
            mov[k:] = i_env[:len(i_env) - k] if k else i_env
            return e_env - mov
        mov = np.full_like(e_env, np.nan)
        mov[k:] = e_env[:len(e_env) - k] if k else e_env
        return mov - i_env

    ov0 = overlap(0)
    full_ov = float(np.nanmax(ov0))
    m["engaged_length_mm"] = float(np.sum(ov0 > 0.5 * full_ov) * dz / MM)
    m["engaged_length_any_mm"] = float(np.sum(ov0 > 0.0) * dz / MM)
    k_dis = k_half = None
    k_f = {f: None for f in (0.75, 0.9, 0.95)}
    for k in range(0, int(40 * MM / dz)):
        ov = overlap(k)
        for f in k_f:
            if k_f[f] is None and not np.any(ov > f * full_ov):
                k_f[f] = k
        if k_half is None and not np.any(ov > 0.5 * full_ov):
            k_half = k
        if not np.any(ov > 0.0):
            k_dis = k
            break
    # THE disengagement of the joint model: the rise (moving part shifted up the axis) after which the two threaded
    # zones -- where the ridges overlap radially by at least 90 % of the full overlap -- no longer overlap: ContactBench's
    # "engaged length" (ENGAGED_LEN, ~9.4 mm on every bottle / bulb pair, the thread's first contact expected that far
    # above the seat).  Axisymmetric (radius envelopes), so it does not jump with the phase of the ridge ends.
    m["engaged_rise_mm"] = float(k_half * dz / MM)
    m["engaged_rise_by_depth_mm"] = {str(f): float(k * dz / MM) for f, k in k_f.items() if k is not None}
    m["envelope_clear_rise_mm"] = float(k_dis * dz / MM) if k_dis is not None else None
    band_c = (int_crest + 0.02 * MM, ext_crest - 0.02 * MM)
    c_sup = disengage_columns(fx, fr_sup, lead, band_c)
    c_tight = disengage_columns(fx, fr_tight, lead, band_c)
    c_mid = disengage_columns(fx, fr_seat, lead, band_c)
    m.update(lift_off_turns_support=c_sup["disengage_turns"], lift_off_turns_tight=c_tight["disengage_turns"],
             engaged_at_seat=c_mid["engaged_at_seat"], column_overlap_at_seat_mm=c_mid.get("column_overlap_at_seat_mm"),
             lift_off_turns_nominal=c_mid["disengage_turns"],
             loosen_turns_gravity=m["take_up_turns"] + c_sup["disengage_turns"])
    m["disengage_rise_mm"] = m["engaged_rise_by_depth_mm"][str(DISENGAGE_DEPTH)]
    m["disengage_turns"] = m["disengage_rise_mm"] * MM / lead
    m["label_revs"] = pp.get("revs") or pp.get("label_revs")
    # mass-relevant geometry of the moving part in its seated pose (pair frame)
    m["moving_bounds_mm"] = (fr_seat.bounds / MM + np.r_[ax, 0.0] / MM).tolist()
    m["moving_volume_mm3"] = float(fr.volume / MM ** 3)
    m["static_top_mm"] = float(max([fx.bounds[1][2]] + [o.bounds[1][2] for o in others]) / MM)
    if pp.get("pocket_phase") is not None:
        m["pocket_hex_phase_deg"] = float(np.degrees(pp["pocket_phase"]))
    return m


def _flank_lines(tm, rr, zmid, z0, z1) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper flank heights of ONE ridge (the one nearest zmid at the middle radius) at each radius in rr."""
    iv = ridges(tm, rr[len(rr) // 2], z0, z1)
    c0 = iv[np.argmin(np.abs(0.5 * (iv[:, 0] + iv[:, 1]) - zmid))].mean()
    lo, hi = [], []
    for r in rr:
        iv = ridges(tm, r, z0, z1)
        k = np.argmin(np.abs(0.5 * (iv[:, 0] + iv[:, 1]) - c0))
        lo.append(iv[k, 0])
        hi.append(iv[k, 1])
    return np.array(lo), np.array(hi)


def disengage_columns(static: trimesh.Trimesh, moving: trimesh.Trimesh, lead: float, band: tuple[float, float],
                      n_theta: int = 1440, n_r: int = 5, max_turns: float = 14.0) -> dict:
    """Turns along the helix (right hand: up = counter-clockwise) from the seated pose until the moving part can be
    lifted straight off: in every vertical column (r, theta) of the radial overlap band, all its material lies above
    all of the static part's.  Columns every 360 / n_theta deg on n_r radii (axis frame, seated pose given)."""
    th = np.arange(n_theta) * 2 * np.pi / n_theta
    rs = np.linspace(band[0], band[1], n_r)
    R, TH = np.meshgrid(rs, th)                        # (n_theta, n_r)
    xy = np.stack([R.ravel() * np.cos(TH.ravel()), R.ravel() * np.sin(TH.ravel())], 1)

    def column(tm, top: bool) -> np.ndarray:
        o = np.c_[xy, np.full(len(xy), tm.bounds[0][2] - 0.01)]
        loc, idx, _ = tm.ray.intersects_location(o, np.tile([0.0, 0.0, 1.0], (len(o), 1)), multiple_hits=True)
        out = np.full(len(o), -np.inf if top else np.inf)
        if top:
            np.maximum.at(out, idx, loc[:, 2])
        else:
            np.minimum.at(out, idx, loc[:, 2])
        return out.reshape(n_theta, n_r)

    s_top, m_bot = column(static, True), column(moving, False)
    both = np.isfinite(s_top)

    def blocked(k: int) -> float:
        mb = np.roll(m_bot, k, axis=0) + k * lead / n_theta      # rotated by +k steps and lifted along the helix
        d = np.where(both & np.isfinite(mb), s_top - mb, -np.inf)
        return float(d.max())

    g = np.array([blocked(k) for k in range(int(max_turns * n_theta))])
    stuck = np.where(g > 0.0)[0]
    if not len(stuck):
        return {"disengage_turns": 0.0, "engaged_at_seat": False}
    k = int(stuck.max()) + 1
    return {"disengage_turns": k / n_theta, "engaged_at_seat": bool(g[0] > 0.0),
            "column_overlap_at_seat_mm": g[0] / MM, "columns": [n_theta, n_r]}


def _posed(tm: trimesh.Trimesh, yaw: float, lift: float) -> trimesh.Trimesh:
    out = tm.copy()
    out.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0, 0, 1]))
    out.apply_translation([0.0, 0.0, lift])
    return out


def _gaps(static: trimesh.Trimesh, moving: trimesh.Trimesh, r: float, lead: float) -> tuple[float, float]:
    """Median axial gaps below and above the moving part's ridges to the static ridges, on vertical lines at radius r
    every 15 deg (only moving ridges with a static ridge less than one lead away on both sides count)."""
    below, above = [], []
    for phi in np.radians(np.arange(0.0, 360.0, 15.0)):
        s = material_z(static, r, phi)
        for a, b in material_z(moving, r, phi):
            lo = s[s[:, 1] <= a + 1e-9]
            hi = s[s[:, 0] >= b - 1e-9]
            if len(lo) and len(hi) and hi[:, 0].min() - lo[:, 1].max() < lead:
                below.append(a - lo[:, 1].max())
                above.append(hi[:, 0].min() - b)
    if not below:
        raise ValueError("no moving ridge between two static ridges")
    return float(np.median(below)), float(np.median(above))


def _grooves_to_ridges(tm, r, z0, z1) -> np.ndarray:
    """Material intervals of an INTERNAL thread at radius r (between its crest and root): its ridges."""
    return ridges(tm, r, z0, z1)


def _median_width(iv: np.ndarray, lead: float) -> float:
    w = iv[:, 1] - iv[:, 0] if len(iv) else np.zeros(0)
    w = w[(w > 0.02 * lead) & (w < 0.98 * lead)]
    return float(np.median(w)) if len(w) else np.nan


def _thread_zone(tm, zs, root, crest) -> tuple[float, float]:
    """z range where the external part's section spans root..crest (the thread, not the shank or the head)."""
    zz = []
    for z in zs[::10]:
        try:
            lo, hi = ring_radii(tm, z)
        except (ValueError, AttributeError):
            continue
        if hi - lo > 0.6 * (crest - root) and hi < crest + 0.3 * MM:
            zz.append(z)
    return float(min(zz)), float(max(zz))


@functools.lru_cache(maxsize=None)
def pairs(kit_root: str | None = None) -> list[tuple[str, dict]]:
    """Every installed pair: (kind, choice)."""
    from ..kit import load_kit

    kit = load_kit(kit_root)
    out = []
    for n in (1, 2, 3):
        for v in kit[f"bottle-{n}"].groups[0].variants:
            out.append(("cap", {"asset": f"bottle-{n}", "t": v.label}))
    for n in (1, 2, 3):
        a = kit[f"lightbulb-{n}"]
        for (d, t), _ in a.combinations:
            out.append(("bulb", {"asset": f"lightbulb-{n}", "d": d, "t": t}))
    for v in kit["bolt"].groups[0].variants:
        out.append(("nut" if _revs(v.label) else "nut_block", {"l": v.label}))
    for v in kit["screw"].groups[0].variants:
        out.append(("screw", {"l": v.label}))
    return out
