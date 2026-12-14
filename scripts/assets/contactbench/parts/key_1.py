"""Key 1 (``key-1``): the blade collides as convex pieces of its CAD profile, so it slides into the lock module's keyway.

Key 1 is a 2.5 mm printed plate (key frame: blade along +x, tip at x = 38.66 mm, plate z 0..2.5) whose blade has a
paracentric (zig-zag) profile.  In the lock module's keyway (``mechanisms/lock_module.py``: CAD keyway polygon,
3.0 x 9.5 mm) it has 0.246 mm of clearance per side.  CoACD's pieces bulge up to 0.46 mm (IMPORT_REPORT), so they
would jam it.  Here:

* blade (x >= ``SHOULDER_X_MM``, where the bow's flare ends): five convex pieces, each the convex hull of the CAD
  material inside one convex region of the profile (``BLADE_REGIONS``: half-planes in the key's y-z plane).  Each
  region's section is convex, so the pieces follow the profile exactly (<= 0.01 mm) and keep the tip's taper.  Along the
  blade a hull fills the bitting notches of its region (up to 1.5 mm on the bitting edge): the printed lock has no
  pins, so the bitting does nothing in it.  The bitting envelope keeps the keyway's 0.25 mm;
* bow (x <= ``SHOULDER_X_MM``): the kit's CoACD pieces of the key (``rigid.DEFAULT_DECOMP``), cut at the same plane.
  The bow is what a hand grasps, and the 2.5 mm plate faces stay flat.

``check()`` measures the profile pieces against the CAD sections and the seated key against the keyway (used by the
tests); ``keyway_play_deg()`` is the seated blade's free turn in the keyway (+3.21 / -3.32 deg: the lost motion
between the key and the plug).
"""

from __future__ import annotations

import numpy as np
import trimesh

MM = 1e-3
SHOULDER_X_MM = 12.55        # the bow's flare meets the blade's 9.0 mm width (CAD: y = +-4.5 for x >= 12.55)
# convex regions of the blade profile, half-planes a * y + b * z <= c (key frame, mm).  In the lock module's frame
# (x_m = 1.25 - z, y_m = -y) they are the top cap (y_m >= 3.5), the right spine (x_m >= 0.25, y_m 1.0..3.5), the band
# under the groove (x_m <= 0.25, y_m 1.0..2.0), the left column (x_m <= -0.25, y_m -1.2..1.0) and the lower column
# with the diagonal web (x_m >= -0.25, y_m <= 0.021).  No cut runs along a face of the profile (a face on a cut would
# join both regions' hulls across a groove).
BLADE_REGIONS = {
    "cap": [(1.0, 0.0, -3.5)],
    "spine": [(-1.0, 0.0, 3.5), (1.0, 0.0, -1.0), (0.0, 1.0, 1.0)],
    "band": [(-1.0, 0.0, 2.0), (1.0, 0.0, -1.0), (0.0, -1.0, -1.0)],
    "column": [(-1.0, 0.0, 1.0), (1.0, 0.0, 1.2), (0.0, -1.0, -1.5)],
    "web": [(-1.0, 0.0, 0.021), (0.0, 1.0, 1.5)],
}


def _clip_faces(polys: list[np.ndarray], n: np.ndarray, o: np.ndarray) -> list[np.ndarray]:
    """Sutherland-Hodgman: every polygon (k x 3) cut to the side ``n . (p - o) >= 0``."""
    out = []
    for P in polys:
        d = (P - o) @ n
        if (d >= 0.0).all():
            out.append(P)
            continue
        if (d < 0.0).all():
            continue
        res = []
        k = len(P)
        for i in range(k):
            j = (i + 1) % k
            if d[i] >= 0.0:
                res.append(P[i])
            if d[i] * d[j] < 0.0:
                res.append(P[i] + (d[i] / (d[i] - d[j])) * (P[j] - P[i]))
        if len(res) >= 3:
            out.append(np.asarray(res))
    return out


def material_hull(mesh: trimesh.Trimesh, planes) -> trimesh.Trimesh | None:
    """Convex hull of the surface of ``mesh`` inside the half-spaces ``[(n, o)]`` (keep ``n . (p - o) >= 0``): the
    hull of the CAD material in a convex region when that material is convex.  No caps are needed (slicing with
    trimesh would need shapely)."""
    tri = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
    polys = list(tri)
    for n, o in planes:
        n = np.asarray(n, float) / np.linalg.norm(n)
        o = np.asarray(o, float)
        polys = _clip_faces(polys, n, o)
        if not polys:
            return None
    pts = np.vstack(polys)
    return trimesh.convex.convex_hull(pts)


def region_hull(mesh: trimesh.Trimesh, halfplanes, x_lo: float) -> trimesh.Trimesh | None:
    """Convex hull of the material of ``mesh`` with x >= ``x_lo`` inside the prism ``a y + b z <= c`` (mm)."""
    planes = [((1.0, 0.0, 0.0), (x_lo, 0.0, 0.0))]
    for a, b, c in halfplanes:
        n = -np.array([0.0, a, b])
        o = np.array([0.0, a, b]) * (c * MM) / (a * a + b * b)      # a point on the line a y + b z = c
        planes.append((n, o))
    return material_hull(mesh, planes)


def blade_pieces(mesh: trimesh.Trimesh) -> dict[str, trimesh.Trimesh]:
    out = {}
    for name, hp in BLADE_REGIONS.items():
        h = region_hull(mesh, hp, SHOULDER_X_MM * MM)
        if h is None or h.volume < 1e-12:
            raise ValueError(f"key_1: blade region {name!r} holds no material")
        out[name] = h
    return out


def bow_pieces(part) -> list[trimesh.Trimesh]:
    """The kit's CoACD pieces of the key cut at the shoulder plane (x <= SHOULDER_X_MM)."""
    from .. import collision, rigid

    pieces = collision.decompose(part.mesh(), part.sha256, rigid.DEFAULT_DECOMP)
    out = []
    for p in pieces:
        if p.bounds[0][0] >= SHOULDER_X_MM * MM - 1e-9:
            continue
        if p.bounds[1][0] <= SHOULDER_X_MM * MM:
            out.append(p)
            continue
        h = material_hull(p, [((-1.0, 0.0, 0.0), (SHOULDER_X_MM * MM, 0.0, 0.0))])
        if h is not None and h.volume > 1e-12:
            out.append(h)
    return out


def collision(part) -> list[dict] | None:
    if part.name != "key_1":
        return None
    mesh = part.mesh()
    shapes = [{"mesh": h, "name": f"key_1_blade_{n}"} for n, h in blade_pieces(mesh).items()]
    shapes += [{"mesh": h, "name": f"key_1_bow_{i:02d}"} for i, h in enumerate(bow_pieces(part))]
    return shapes


def _seated_outlines(pieces: dict, zs=(18.0, 25.0, 30.0, 35.0, 40.0), per_edge: int = 40) -> np.ndarray:
    """Dense outline points (module frame, mm) of the seated blade pieces' sections at heights ``zs``."""
    from ..mechanisms import lock_module as LM

    T = LM.key_pose_cad(LM.KEY_SEAT_MM * MM)
    out = []
    for h in pieces.values():
        ht = h.copy()
        ht.apply_transform(T)
        for z in zs:
            sec = ht.section(plane_origin=[0.0, 0.0, z * MM], plane_normal=[0.0, 0.0, 1.0])
            if sec is None:
                continue
            for e in sec.discrete:
                e = e[:, :2] / MM
                f = np.linspace(0.0, 1.0, per_edge, endpoint=False)[:, None]
                out.append(np.vstack([e[i] + f * (e[(i + 1) % len(e)] - e[i]) for i in range(len(e))]))
    return np.vstack(out)


def keyway_play_deg(part) -> tuple[float, float]:
    """The seated blade's free rotation in the keyway about the plug axis (+z, CAD): (positive, negative) [deg],
    each the largest turn from the CAD fit before a blade outline leaves the keyway polygon."""
    from matplotlib.path import Path as MPath

    from ..mechanisms import lock_module as LM

    pts = _seated_outlines(blade_pieces(part.mesh()))
    kw = MPath(LM.KEYWAY_MM)

    def inside(th):
        c, s = np.cos(th), np.sin(th)
        return bool(kw.contains_points(pts @ np.array([[c, s], [-s, c]])).all())

    def limit(sign):
        lo, hi = 0.0, np.deg2rad(20.0)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if inside(sign * mid) else (lo, mid)
        return float(np.degrees(lo))

    if not inside(0.0):
        raise ValueError("key_1: the seated blade is not inside the keyway")
    return limit(1.0), limit(-1.0)


def _section(mesh, x_mm):
    s = mesh.section(plane_origin=[x_mm * MM, 0.0, 0.0], plane_normal=[1.0, 0.0, 0.0])
    return [e[:, 1:] / MM for e in s.discrete] if s is not None else []


def check(part) -> dict:
    """Blade pieces vs the CAD: per section (x 14 .. 36 mm), the largest distance between the pieces' union outline
    and the CAD outline, outside the bitting edge; and the blade's clearance in the lock's keyway (key seated as
    ``lock_module.key_pose_cad``)."""
    from matplotlib.path import Path as MPath

    from ..mechanisms import lock_module as LM

    mesh = part.mesh()
    pieces = blade_pieces(mesh)
    worst_profile, cover_min = 0.0, 1.0
    rng = np.random.default_rng(0)
    for x in (14.0, 20.0, 25.0, 30.0, 35.0):
        cad = _section(mesh, x)
        secs = [_section(h, x) for h in pieces.values()]
        polys = [MPath(s[0]) for s in secs if s]
        # every CAD point is covered by a piece; every piece point off the bitting edge (y <= 2.9) is on the CAD
        pts = rng.uniform([-4.6, -0.1], [4.6, 2.6], (20000, 2))
        in_cad = np.zeros(len(pts), bool)
        for c in cad:
            in_cad ^= MPath(c).contains_points(pts)
        in_pc = np.zeros(len(pts), bool)
        for p in polys:
            in_pc |= p.contains_points(pts, radius=1e-6)
        cover_min = min(cover_min, float(in_pc[in_cad].mean()))
        extra = in_pc & ~in_cad & (pts[:, 0] < 2.9)
        if extra.any():
            cad_pts = np.vstack(cad)
            d = np.min(np.linalg.norm(pts[extra][:, None, :] - cad_pts[None, :, :], axis=2), axis=1)
            worst_profile = max(worst_profile, float(d.max()))
    # seated in the keyway: the pieces' outlines vs the keyway polygon (module frame) at three depths
    kw = MPath(LM.KEYWAY_MM)
    T = LM.key_pose_cad(LM.KEY_SEAT_MM * MM)
    clear = np.inf
    for h in pieces.values():
        ht = h.copy()
        ht.apply_transform(T)
        for z in (18.0, 30.0, 40.0):
            sec = ht.section(plane_origin=[0.0, 0.0, z * MM], plane_normal=[0.0, 0.0, 1.0])
            if sec is None:
                continue
            for e in sec.discrete:
                e = e[:, :2] / MM
                dense = np.vstack([e[i] + np.linspace(0.0, 1.0, 25, endpoint=False)[:, None] * (e[(i + 1) % len(e)] - e[i])
                                   for i in range(len(e))])
                if not kw.contains_points(dense).all():
                    return {"keyway_clearance_mm": -1.0, "piece_outside_keyway": True}
                clear = min(clear, float(LM._poly_dist(dense, LM.KEYWAY_MM).min()))
                # the keyway's reflex corners against the piece's outline
                clear = min(clear, float(LM._poly_dist(LM.KEYWAY_MM, e).min()))
    tip = trimesh.transform_points(np.asarray(mesh.vertices), T)[:, 2].min() / MM
    play = keyway_play_deg(part)
    return {"profile_dev_mm": round(worst_profile, 4), "profile_cover_min": round(cover_min, 4),
            "keyway_clearance_mm": round(clear, 4), "seated_tip_z_mm": round(float(tip), 3),
            "keyway_play_deg": [round(x, 3) for x in play],
            "pieces": {n: int(len(h.vertices)) for n, h in pieces.items()}}
