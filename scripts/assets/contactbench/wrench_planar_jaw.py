"""Build the kit wrench's planar-jaw collision asset (``wrench/wrench_planar_jaw.xml``) from its visual mesh.

The kit's ``wrench.xml`` collides through 16 convex pieces made by an automatic decomposition.  Around the jaw they
do not follow the part: their faces in the jaw lie at about 10.4 and 15.8 deg to the shank instead of parallel, the
opening narrows to 15.4 mm 47 mm out, so the kit's 15.5 mm nut fits only at the mouth.  The printed wrench (its
visual mesh, the CAD's tessellation) has two flat jaw faces, parallel to 0.01 deg and 16.10 mm apart, 10.0 deg off
the shank, and a round throat behind them.

This script rebuilds every piece from the visual mesh (the kit's other pieces stand 0.27-0.54 mm outside the part):
* the two jaw faces are fitted to the visual mesh's side-wall triangles that face the opening, and made exactly
  parallel (their mean normal; each keeps its own fitted offset);
* each prong is one convex piece: the material on the prong's side of its jaw face and ahead of the throat;
* the material behind the jaw opening is cut into wedges about the throat's centre (the throat is a circular arc,
  so a 15 deg wedge's chord stands 0.08 mm into it), the head's back beyond into sectors halved along their length
  until their hulls stand within ``TOL`` of the part (the concave neck);
* the shank and its neck are one piece each, the ring round the hanging hole 30 deg wedges about the hole's centre;
* every piece is the convex hull of the material inside its cell: the visual mesh's vertices inside it, the points
  where the mesh's edges cross its walls, and the points where its walls meet inside the material.

It checks the result against the visual mesh: how far any collision surface lies outside the part (protrusion) and
how far any point of the part's surface lies outside every piece (coverage), for the new set and the kit's.

    python scripts/assets/contactbench/wrench_planar_jaw.py [--check]
"""

from __future__ import annotations

import argparse
import math
import re
import struct
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[3] / "dexsuite/models/objects/contactbench/wrench"
NAME = "wrench_planar_jaw"
X_HEAD = 20.72      # mm: the head (the jaw and the throat) from here along the shank's axis
X_NECK = 17.5       # mm: the shank's narrowest section (the outline turns concave here, into the head)
X_RING = -40.0      # mm: the ring round the hanging hole up to here
THROAT_DEG = 15.0   # per wedge about the throat's centre: the chord stands 0.08 mm into the throat (r 9.28 mm)
THROAT_R = 12.0     # mm: the throat's wedges are split here; the head's back beyond is cut into OUTER_DEG sectors
OUTER_DEG = 30.0
RING_DEG = 30.0     # per wedge about the hole's centre: the chord stands 0.17 mm into the 10 mm hole
TOL = 0.15          # mm: the head's back is split along its length until its pieces stand no further outside
SAMPLE = 6000       # points per piece surface for the checks


# ── meshes ───────────────────────────────────────────────────────────────────────────────────────────────────────
def read_stl(path: Path) -> np.ndarray:
    b = path.read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("x", "<u2")]))
    return a["v"].reshape(-1, 3, 3).astype(float)


def read_obj(path: Path) -> np.ndarray:
    return np.array([[float(x) for x in ln.split()[1:4]] for ln in path.read_text().splitlines() if ln.startswith("v ")])


def write_obj(path: Path, V: np.ndarray, F: np.ndarray) -> None:
    path.write_text("".join(f"v {x:.9f} {y:.9f} {z:.9f}\n" for x, y, z in V)
                    + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))


def hull(points: np.ndarray):
    """(vertices, outward-oriented faces, facet planes (n, d) with n.x <= d inside) of the points' convex hull."""
    h = ConvexHull(points)
    V = points[h.vertices]
    remap = {int(v): i for i, v in enumerate(h.vertices)}
    F = np.array([[remap[int(i)] for i in s] for s in h.simplices])
    c = V.mean(0)
    for k, (a, b, cc) in enumerate(F):
        if np.cross(V[b] - V[a], V[cc] - V[a]) @ (V[a] - c) < 0:
            F[k] = (a, cc, b)
    planes = h.equations                      # n.x + e <= 0 inside
    return V, F, planes


def sample_surface(T: np.ndarray, n: int, rng) -> np.ndarray:
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    k = rng.choice(len(T), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return T[k, 0] + u[:, None] * (T[k, 1] - T[k, 0]) + v[:, None] * (T[k, 2] - T[k, 0])


def inside_solid(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Points inside the closed mesh (rays along +z, crossings counted; the ray is nudged off edges)."""
    e = np.array([1.3e-7, 0.7e-7, 0.0])
    out = np.zeros(len(P), bool)
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    for i, p in enumerate(P + e):
        # 2D point-in-triangle in xy, then the crossing must be above p
        v0, v1, v2 = A[:, :2] - p[:2], B[:, :2] - p[:2], C[:, :2] - p[:2]
        c0 = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        c1 = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        c2 = v2[:, 0] * v0[:, 1] - v2[:, 1] * v0[:, 0]
        m = ((c0 > 0) & (c1 > 0) & (c2 > 0)) | ((c0 < 0) & (c1 < 0) & (c2 < 0))
        if not m.any():
            continue
        s = c0[m] + c1[m] + c2[m]
        z = (c1[m] * A[m, 2] + c2[m] * B[m, 2] + c0[m] * C[m, 2]) / s
        out[i] = int((z > p[2]).sum()) % 2 == 1
    return out


def dist_to_mesh(T: np.ndarray, P: np.ndarray, batch: int = 64) -> np.ndarray:
    """Unsigned distance of each point to the triangle soup (exact point-triangle distance)."""
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    AB, AC = B - A, C - A
    out = np.empty(len(P))
    for s in range(0, len(P), batch):
        p = P[s:s + batch, None, :]
        ap = p - A
        d1, d2 = (ap * AB).sum(-1), (ap * AC).sum(-1)
        bp = p - B
        d3, d4 = (bp * AB).sum(-1), (bp * AC).sum(-1)
        cp = p - C
        d5, d6 = (cp * AB).sum(-1), (cp * AC).sum(-1)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        denom = np.where(np.abs(va + vb + vc) < 1e-18, 1e-18, va + vb + vc)
        v, w = vb / denom, vc / denom
        Q = A + v[..., None] * AB + w[..., None] * AC                  # inside the face
        def seg(a, b, t):
            return a + np.clip(t, 0, 1)[..., None] * (b - a)
        tab = d1 / np.where(np.abs(d1 - d3) < 1e-18, 1e-18, d1 - d3)
        tac = d2 / np.where(np.abs(d2 - d6) < 1e-18, 1e-18, d2 - d6)
        tbc = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-18, 1e-18, (d4 - d3) + (d5 - d6))
        cand = [Q, seg(A, B, tab), seg(A, C, tac), seg(B, C, tbc)]
        inside = (va >= 0) & (vb >= 0) & (vc >= 0)
        dist = np.stack([np.linalg.norm(q - p, axis=-1) for q in cand])     # (4, b, T)
        dist[0] = np.where(inside, dist[0], np.inf)
        out[s:s + batch] = dist.min(0).min(-1)
    return out


# ── the jaw ──────────────────────────────────────────────────────────────────────────────────────────────────────
def fit_jaw(T: np.ndarray):
    """The jaw faces (unit normal n2 into the opening from the upper face, offsets of both faces along n2), the jaw
    axis (out of the opening), the mid-line point and the throat's centre and radius, all in the xy plane (mm)."""
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm = nrm / (2 * area[:, None])
    ctr = T.mean(1)
    side = (np.abs(nrm[:, 2]) < 0.05) & (ctr[:, 0] > X_HEAD)
    ang = np.degrees(np.arctan2(nrm[:, 1], nrm[:, 0]))
    faces = []
    for sel in (side & (ctr[:, 1] > 0) & (np.abs(ang + 80) < 8), side & (ctr[:, 1] < 0) & (np.abs(ang - 100) < 8)):
        P = T[sel].reshape(-1, 3)[:, :2]
        w = np.repeat(area[sel], 3)
        mu = (P * w[:, None]).sum(0) / w.sum()
        ev, V = np.linalg.eigh(((P - mu).T * w) @ (P - mu))
        n = V[:, 0] * np.sign(V[:, 0] @ nrm[sel].mean(0)[:2])
        faces.append((n, mu, P))
    (n_up, p_up, P_up), (n_lo, p_lo, P_lo) = faces
    skew = math.degrees(math.acos(min(1.0, float(-n_up @ n_lo))))
    n2 = n_up - n_lo
    n2 /= np.linalg.norm(n2)                    # the common normal, from the upper face into the opening (-v)
    v = -n2                                     # toward the upper prong
    u = np.array([v[1], -v[0]])                 # the jaw axis, out of the opening (+x side)
    if u[0] < 0:
        u = -u
    t_up, t_lo = float(p_up @ v), float(p_lo @ v)
    mid = 0.5 * (t_up + t_lo)
    s_ends = [(P @ u).min() for P in (P_up, P_lo)]
    # the throat: the outline points between the faces' inner ends, a circle fitted to them
    sec = []
    for tri in T:
        z = tri[:, 2]
        for i in range(3):
            a, b = tri[i], tri[(i + 1) % 3]
            if (a[2] - 0.0) * (b[2] - 0.0) < 0:
                sec.append(a + (b - a) * (0.0 - a[2]) / (b[2] - a[2]))
    sec = np.unique(np.round(np.array(sec)[:, :2], 6), axis=0)
    s, t = sec @ u, sec @ v - mid
    s0 = max(s_ends)
    depth = abs(t_up - mid) * 1.5                 # the throat lies within this of the faces' inner ends
    m = (np.abs(t) < 0.98 * abs(t_up - mid)) & (s < s0 - 0.2) & (s > s0 - depth)
    A = np.c_[2 * s[m], 2 * t[m], np.ones(m.sum())]
    sol = np.linalg.lstsq(A, s[m] ** 2 + t[m] ** 2, rcond=None)[0]
    cs, ct = sol[0], sol[1]
    R = math.sqrt(sol[2] + cs ** 2 + ct ** 2)
    resid = np.abs(np.hypot(s[m] - cs, t[m] - ct) - R).max()
    centre = cs * u + (ct + mid) * v
    return dict(u=u, v=v, t_up=t_up, t_lo=t_lo, mid=mid, s_inner=s_ends, skew_deg=skew, gap=t_up - t_lo,
                axis_deg=math.degrees(math.atan2(u[1], u[0])), centre=centre, R=R, resid=resid,
                flat=[float(np.abs((P - p) @ n).max()) for n, p, P in faces])


# ── cells and pieces ─────────────────────────────────────────────────────────────────────────────────────────────
def cell_points(T: np.ndarray, H: list) -> np.ndarray:
    """The material inside the cell {x: n.x <= d for (n, d) in H} (vertical walls, n in the xy plane): the mesh's
    vertices inside, its edges' crossings with each wall, and the walls' meeting lines through the material."""
    V = T.reshape(-1, 3)
    def inside(P, skip=-1, eps=1e-9):
        ok = np.ones(len(P), bool)
        for k, (n, d) in enumerate(H):
            if k != skip:
                ok &= P[:, :2] @ n <= d + eps
        return ok
    pts = [V[inside(V)]]
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    for k, (n, d) in enumerate(H):
        fa, fb = E[:, 0, :2] @ n - d, E[:, 1, :2] @ n - d
        m = fa * fb < 0
        X = E[m, 0] + (E[m, 1] - E[m, 0]) * (fa[m] / (fa[m] - fb[m]))[:, None]
        pts.append(X[inside(X, skip=k, eps=1e-7)])
    for i in range(len(H)):
        for j in range(i + 1, len(H)):
            (n1, d1), (n2, d2) = H[i], H[j]
            M = np.array([n1, n2])
            if abs(np.linalg.det(M)) < 1e-9:
                continue
            xy = np.linalg.solve(M, [d1, d2])
            Q = np.array([[xy[0], xy[1], 0.0]])
            if not inside(Q, eps=1e-6)[0]:
                continue
            z = vertical_hits(T, xy)
            if len(z) >= 2:
                pts.append(np.array([[xy[0], xy[1], z.min()], [xy[0], xy[1], z.max()]]))
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def vertical_hits(T: np.ndarray, xy) -> np.ndarray:
    p = np.asarray(xy, float)
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    v0, v1, v2 = A[:, :2] - p, B[:, :2] - p, C[:, :2] - p
    c0 = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    c1 = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    c2 = v2[:, 0] * v0[:, 1] - v2[:, 1] * v0[:, 0]
    m = ((c0 >= 0) & (c1 >= 0) & (c2 >= 0)) | ((c0 <= 0) & (c1 <= 0) & (c2 <= 0))
    s = c0[m] + c1[m] + c2[m]
    ok = np.abs(s) > 1e-12
    return (c1[m][ok] * A[m][ok, 2] + c2[m][ok] * B[m][ok, 2] + c0[m][ok] * C[m][ok, 2]) / s[ok]


def protrusion(T: np.ndarray, V: np.ndarray, F: np.ndarray, rng, n: int = SAMPLE) -> float:
    """How far the hull's surface stands outside the part (mm, the largest over sampled points)."""
    P = sample_surface(V[F], n, rng)
    out = ~inside_solid(T, P)
    if not out.any():
        return 0.0
    return float(dist_to_mesh(T, P[out]).max())


def halfspace(n, through) -> tuple:
    n = np.asarray(n, float) / np.linalg.norm(n)
    return (n, float(n @ np.asarray(through, float)))


def wedges(T, C, a0, span, deg, extra, r_in, r_out, tol, tag, rng):
    """Cells about ``C`` from angle ``a0`` counter-clockwise over ``span``, at most ``deg`` each, between the radii
    ``r_in`` and ``r_out`` (straight cuts across each wedge's bisector), inside the half-spaces ``extra``; a cell is
    halved along its length while its hull stands more than ``tol`` outside the part (None: never)."""
    out = []
    K = max(1, math.ceil(math.degrees(span) / deg - 1e-9))
    for k in range(K):
        b0, b1 = a0 + span * k / K, a0 + span * (k + 1) / K
        d0, d1 = np.array([math.cos(b0), math.sin(b0)]), np.array([math.cos(b1), math.sin(b1)])
        w0 = halfspace([d0[1], -d0[0]], C)                            # left of the ray at b0 (counter-clockwise)
        w1 = halfspace([-d1[1], d1[0]], C)                            # right of the ray at b1
        bis = np.array([math.cos(0.5 * (b0 + b1)), math.sin(0.5 * (b0 + b1))])
        stack = [(r_in, r_out)]
        while stack:
            r0, r1 = stack.pop()
            H = extra + [w0, w1] + ([halfspace(-bis, C + bis * r0)] if r0 > 0 else []) + (
                [halfspace(bis, C + bis * r1)] if r1 < 200 else [])
            P = cell_points(T, H)
            if len(P) < 8:
                continue
            try:
                V, F, _ = hull(P)
            except Exception:
                continue
            pr = protrusion(T, V, F, rng)
            rr = (V[:, :2] - C) @ bis
            lo, hi = max(r0, rr.min()), min(r1, rr.max())
            if tol is not None and pr > tol and hi - lo > 1.0:
                mid = 0.5 * (lo + hi)
                stack += [(r0, mid), (mid, r1)]
                continue
            out.append((f"{tag}{k:02d}_{r0:05.2f}", V, F, pr))
    return out


def body(T: np.ndarray, rng):
    """The shank, its neck into the head and the ring round the hanging hole (x < X_HEAD)."""
    V2 = T.reshape(-1, 3)[:, :2]
    hole = V2[(V2[:, 0] < X_RING) & (np.abs(V2[:, 1]) < 5.5) & (V2[:, 0] > -55.0)]
    r = np.linalg.norm(hole - hole.mean(0), axis=1)
    centre = hole[r < 5.5].mean(0)
    pieces = []
    for name, lo, hi in (("shank", X_RING, X_NECK), ("neck", X_NECK, X_HEAD)):
        H = [halfspace([-1.0, 0.0], [lo, 0.0]), halfspace([1.0, 0.0], [hi, 0.0])]
        V, F, _ = hull(cell_points(T, H))
        pieces.append((name, V, F, protrusion(T, V, F, rng)))
    pieces += wedges(T, centre, 0.0, 2 * math.pi, RING_DEG, [halfspace([1.0, 0.0], [X_RING, 0.0])], 0.0, 200.0,
                     None, "ring", rng)
    return pieces


def build(T: np.ndarray, J: dict, rng):
    """The head's pieces: [(name, V, F, protrusion)]."""
    u, v = J["u"], J["v"]
    C = J["centre"]
    head = halfspace([-1.0, 0.0], [X_HEAD, 0.0])                     # x >= X_HEAD
    pieces = []
    # the prongs: beyond the jaw face, ahead of the radial line from the throat's centre through the face's end
    ends = {}
    for name, t_face, sgn in (("prong_upper", J["t_up"], 1.0), ("prong_lower", J["t_lo"], -1.0)):
        s_in = J["s_inner"][0 if sgn > 0 else 1]
        end = s_in * u + t_face * v
        ends[name] = end
        face = halfspace(-sgn * v, end)                               # material: sgn * (x.v) >= t_face
        r = end - C
        back_n = np.array([r[1], -r[0]]) * sgn                        # the radial line's normal, toward the back
        if back_n @ u > 0:
            back_n = -back_n
        back = halfspace(back_n, end)
        H = [head, face, back]
        P = cell_points(T, H)
        V, F, _ = hull(P)
        pieces.append((name, V, F, protrusion(T, V, F, rng)))
    # the wedges about the throat's centre, from the upper face's end round the back to the lower's: the throat's
    # (up to THROAT_R) one piece each, the head's back beyond in OUTER_DEG sectors split along their length
    a_up = math.atan2(*(ends["prong_upper"] - C)[::-1])
    a_lo = math.atan2(*(ends["prong_lower"] - C)[::-1])
    span = (a_lo - a_up) % (2 * math.pi)                              # counter-clockwise, through the back
    pieces += wedges(T, C, a_up, span, THROAT_DEG, [head], 0.0, THROAT_R, None, "throat", rng)
    pieces += wedges(T, C, a_up, span, OUTER_DEG, [head], THROAT_R, 200.0, TOL, "back", rng)
    return pieces


def coverage(T: np.ndarray, hulls: list, rng, n: int = 40000) -> tuple:
    """(largest distance of a point of the part's surface outside every piece, mm; share of points outside by more
    than 0.02 mm)."""
    P = sample_surface(T, n, rng)
    best = np.full(n, np.inf)
    for planes in hulls:
        best = np.minimum(best, (P @ planes[:, :3].T + planes[:, 3]).max(1))
    return float(max(0.0, best.max())), float((best > 0.02).mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="only check (do not write the asset)")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    xml = (ROOT / "wrench.xml").read_text()
    off = np.array([float(x) for x in re.search(r'name="wrench_visual"[^>]*pos="([^"]+)"', xml).group(1).split()])
    T = read_stl(ROOT / "meshes/visual/wrench.stl") * 1e3 + off * 1e3      # mm, the wrench body frame
    J = fit_jaw(T)
    print(f"jaw faces (visual mesh): skew {J['skew_deg']:.4f} deg, flatness {J['flat'][0]:.3f} / {J['flat'][1]:.3f} mm, "
          f"{J['gap']:.3f} mm apart, axis {J['axis_deg']:.3f} deg off the shank; throat radius {J['R']:.3f} mm "
          f"(fit within {J['resid']:.3f} mm), centre {J['centre'].round(3)} mm")
    kit = []
    for p in sorted((ROOT / "meshes/collision/wrench").glob("*.obj")):
        V = read_obj(p) * (1e3 if np.abs(read_obj(p)).max() < 1 else 1.0) + off * 1e3
        kit.append((p.stem, V))
    kit_h = [hull(V) for _, V in kit]
    print("kit pieces:", ", ".join(f"{nm} {protrusion(T, V, F, rng, 3000):.3f}" for (nm, _), (V, F, _) in zip(kit, kit_h)),
          "mm outside the part")
    print("kit coverage: %.3f mm, %.4f of the surface outside by > 0.02 mm" % coverage(T, [h[2] for h in kit_h], rng))
    head = build(T, J, rng)
    rest = body(T, rng)
    pieces = head + rest
    for grp in ("prong", "throat", "back", "shank", "neck", "ring"):
        sel = [p for nm, _, _, p in pieces if nm.startswith(grp)]
        print(f"  {grp}: {len(sel)} pieces, standing at most {max(sel):.3f} mm outside the part")
    cov = coverage(T, [hull(V)[2] for _, V, F, _ in pieces], rng)
    print(f"new: {len(pieces)} pieces; coverage %.3f mm, %.4f of the surface outside by > 0.02 mm" % cov)
    for name, V, F, pr in head[:2]:
        d = V[:, :2] @ J["v"]
        print(f"  {name}: inner face at {(d.min() if 'upper' in name else d.max()):.4f} mm along the jaw normal "
              f"(fitted {J['t_up'] if 'upper' in name else J['t_lo']:.4f})")
    if a.check:
        return 0
    out = ROOT / f"meshes/collision/{NAME}"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.obj"):
        f.unlink()
    names = []
    for k, (nm, V, F, _) in enumerate(pieces):
        write_obj(out / f"{k:02d}.obj", (V - off * 1e3) * 1e-3, F)
        names.append(f"{k:02d}")
    meshes = "".join(f'    <mesh name="c_{NAME}_{n}" file="collision/{NAME}/{n}.obj" />\n' for n in names)
    geom = re.search(r'(<geom name="wrench_c00"[^>]*/>)', xml).group(1)
    geoms = "".join("      " + geom.replace('name="wrench_c00"', f'name="wrench_c{n}"')
                    .replace('mesh="c_wrench_00"', f'mesh="c_{NAME}_{n}"') + "\n" for n in names)
    new = re.sub(r'    <mesh name="c_wrench_\d+"[^\n]*\n', "", xml)
    new = new.replace('    <mesh name="v_wrench" file="visual/wrench.stl" />\n',
                      '    <mesh name="v_wrench" file="visual/wrench.stl" />\n' + meshes)
    new = re.sub(r'      <geom name="wrench_c\d+"[^\n]*\n', "", new)
    new = new.replace("    </body>", geoms + "    </body>", 1)
    new = new.replace('model="contactbench_wrench_wrench"', f'model="contactbench_wrench_{NAME}"')
    (ROOT / f"{NAME}.xml").write_text(new)
    print(f"wrote {ROOT / f'{NAME}.xml'} with {len(names)} collision pieces")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
