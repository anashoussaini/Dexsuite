"""Geometry helpers of the insertion family (outlet, USB slot and their free plugs): sections, convex pieces.

Genesis 0.4.3 collides convex shapes, and the plugs have clearances of 0.1-0.4 mm in their slots, so the plugs'
contact geometry is rebuilt from the CAD as convex pieces that follow it to a few hundredths of a millimetre
(CoACD pieces bulge 0.1-3 mm).  A part is cut into SLABS along an axis (a charger's prong axis, a USB plug's axis),
optionally restricted to a lateral WINDOW (one blade, one wall of the USB plug's tube); a slab is grown as long as the
convex hull of the part's surface inside it stays within ``tol`` of the part in every cross-section, so a box-like
blade is one piece, a rounded tip a few.  Pieces that are axis-aligned boxes are returned as boxes.

No shapely here (not in the DexSuite venv): section loops come from ``trimesh``'s path discretisation, areas from
the shoelace formula, nesting from matplotlib's point-in-polygon.
"""

from __future__ import annotations

import numpy as np
import trimesh
from matplotlib.path import Path as MPath

MM = 1e-3


# ── sections ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _lateral(axis: int) -> tuple[int, int]:
    return {0: (1, 2), 1: (0, 2), 2: (0, 1)}[axis]


def section(mesh: trimesh.Trimesh, axis: int, x: float) -> list[dict]:
    """Closed loops of ``mesh`` on the plane {coord[axis] = x}: 2D points in the two other axes (ascending order),
    area, bounds and nesting depth (0 = outer boundary, 1 = hole, ...)."""
    origin = np.zeros(3)
    origin[axis] = x
    normal = np.zeros(3)
    normal[axis] = 1.0
    sec = mesh.section(plane_origin=origin, plane_normal=normal)
    if sec is None:
        return []
    i, j = _lateral(axis)
    out = []
    for d in sec.discrete:
        p3 = np.asarray(d, float)
        p2 = p3[:, [i, j]]
        a = 0.5 * float(np.sum(p2[:-1, 0] * p2[1:, 1] - p2[1:, 0] * p2[:-1, 1]))
        out.append({"p2": p2, "area": abs(a), "lo": p2.min(0), "hi": p2.max(0)})
    for k, lp in enumerate(out):
        lp["depth"] = sum(1 for m, q in enumerate(out) if m != k and q["area"] > lp["area"]
                          and MPath(q["p2"]).contains_point(lp["p2"][0]))
    return out


def _clip_poly(p: np.ndarray, lo, hi) -> np.ndarray:
    """Sutherland-Hodgman clip of a closed 2D polygon (N x 2, last == first or not) to the box [lo, hi]."""
    pts = [tuple(q) for q in p[:-1]] if np.allclose(p[0], p[-1]) else [tuple(q) for q in p]
    for ax in (0, 1):
        for bound, sgn in ((lo[ax], 1.0), (hi[ax], -1.0)):
            if bound is None or not pts:
                continue
            inside = lambda q: sgn * (q[ax] - bound) >= 0.0          # noqa: E731
            new = []
            for k in range(len(pts)):
                a, b = pts[k - 1], pts[k]
                ia, ib = inside(a), inside(b)
                if ia != ib:
                    t = (bound - a[ax]) / (b[ax] - a[ax])
                    new.append(tuple(a[c] + t * (b[c] - a[c]) for c in (0, 1)))
                if ib:
                    new.append(b)
            pts = new
    return np.asarray(pts, float).reshape(-1, 2)


def _area_perim(p: np.ndarray) -> tuple[float, float]:
    if len(p) < 3:
        return 0.0, 0.0
    q = np.vstack([p, p[:1]])
    a = 0.5 * abs(float(np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1])))
    return a, float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())


def region_area(loops: list[dict], window=None) -> tuple[float, float]:
    """Area and perimeter of the solid section (outer loops minus holes) inside ``window`` ((lo2, hi2) or None)."""
    lo, hi = (None, None), (None, None)
    if window is not None:
        lo, hi = window
    area, perim = 0.0, 0.0
    for lp in loops:
        p = _clip_poly(lp["p2"], lo, hi) if window is not None else lp["p2"]
        a, pr = _area_perim(p)
        area += a if lp["depth"] % 2 == 0 else -a
        perim += pr
    return area, perim


# ── clipping and hulls ─────────────────────────────────────────────────────────────────────────────────────────────
def clip_points(mesh: trimesh.Trimesh, lo, hi) -> np.ndarray:
    """The extreme-point candidates of the solid ``mesh`` inside the axis box [lo, hi] (3-vectors, None =
    unbounded): the mesh vertices inside the box, the crossings of mesh edges with the box faces, the crossings of
    triangles with the box edges and the box corners inside the solid, i.e. every vertex of the clipped surface
    and of its caps, so their convex hull is the hull of the solid inside the box (no shapely: trimesh's
    ``slice_mesh_plane`` needs it)."""
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    planes = [(ax, float(val), sgn) for ax in range(3) for val, sgn in ((lo[ax], 1.0), (hi[ax], -1.0))
              if val is not None]

    def inside(P, skip=()):
        ok = np.ones(len(P), bool)
        for k, (ax, val, sgn) in enumerate(planes):
            if k not in skip:
                ok &= sgn * (P[:, ax] - val) >= -1e-12
        return ok

    pts = [V[inside(V)]]
    E = np.asarray(mesh.edges_unique)
    for k, (ax, val, _) in enumerate(planes):                 # mesh edges x box faces
        a, b = V[E[:, 0]], V[E[:, 1]]
        da, db = a[:, ax] - val, b[:, ax] - val
        cross = (da * db) < 0.0
        if cross.any():
            t = (da[cross] / (da[cross] - db[cross]))[:, None]
            P = a[cross] + t * (b[cross] - a[cross])
            P[:, ax] = val
            pts.append(P[inside(P, skip=(k,))])
    for k1 in range(len(planes)):                             # triangles x box edges
        for k2 in range(k1 + 1, len(planes)):
            (a1, v1, _), (a2, v2, _) = planes[k1], planes[k2]
            if a1 == a2:
                continue
            a3 = 3 - a1 - a2
            T = V[F]                                          # (n, 3, 3)
            p1, p2 = T[:, :, a1], T[:, :, a2]
            x0, y0 = p1[:, 0], p2[:, 0]
            e1 = np.stack([p1[:, 1] - x0, p2[:, 1] - y0], 1)
            e2 = np.stack([p1[:, 2] - x0, p2[:, 2] - y0], 1)
            r = np.stack([v1 - x0, v2 - y0], 1)
            det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            good = np.abs(det) > 1e-18
            u = np.where(good, (r[:, 0] * e2[:, 1] - r[:, 1] * e2[:, 0]) / np.where(good, det, 1.0), -1.0)
            w = np.where(good, (e1[:, 0] * r[:, 1] - e1[:, 1] * r[:, 0]) / np.where(good, det, 1.0), -1.0)
            hit = good & (u >= 0) & (w >= 0) & (u + w <= 1)
            if hit.any():
                z = T[hit, 0, a3] + u[hit] * (T[hit, 1, a3] - T[hit, 0, a3]) + w[hit] * (T[hit, 2, a3] - T[hit, 0, a3])
                P = np.zeros((int(hit.sum()), 3))
                P[:, a1], P[:, a2], P[:, a3] = v1, v2, z
                pts.append(P[inside(P, skip=(k1, k2))])
    axes = {ax for ax, _, _ in planes}
    if len(axes) == 3:                                        # box corners inside the solid
        import itertools

        for c in itertools.product(*[[lo[ax], hi[ax]] for ax in range(3)]):
            if None in c:
                continue
            c = np.asarray(c, float)
            ax = 0                                            # test on the section just inside the box
            x = float(c[ax] + (1e-7 if c[ax] == lo[ax] else -1e-7))
            q = c[list(_lateral(ax))]
            n_in = sum(1 for lp in section(mesh, ax, x) if MPath(lp["p2"]).contains_point(q))
            if n_in % 2 == 1:
                pts.append(c[None])
    P = np.vstack(pts) if pts else np.zeros((0, 3))
    return np.unique(np.round(P, 9), axis=0)


def region_hull(mesh: trimesh.Trimesh, lo, hi) -> trimesh.Trimesh | None:
    P = clip_points(mesh, lo, hi)
    if len(P) < 4:
        return None
    try:
        h = trimesh.convex.convex_hull(P)
    except Exception:  # noqa: BLE001 - flat or degenerate point set
        return None
    return h if h.volume > 1e-15 else None


def _box3(axis, x0, x1, window):
    lo, hi = [None] * 3, [None] * 3
    lo[axis], hi[axis] = x0, x1
    if window is not None:
        i, j = _lateral(axis)
        (lo[i], lo[j]), (hi[i], hi[j]) = window
    return lo, hi


def _seg_dist(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distance of 2D points P (n x 2) to the nearest of the segments A[k]-B[k] (m x 2)."""
    AB = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-30)
    out = np.full(len(P), np.inf)
    for k in range(0, len(A), 512):
        a, ab, l2 = A[k:k + 512], AB[k:k + 512], L2[k:k + 512]
        t = np.clip(np.einsum("nmj,mj->nm", P[:, None, :] - a[None], ab) / l2[None], 0.0, 1.0)
        d = np.linalg.norm(P[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2)
        out = np.minimum(out, d.min(axis=1))
    return out


class _Region:
    """The solid cross-section of a part at one station, clipped to a lateral window: even-odd containment and the
    distance of points to it."""

    def __init__(self, loops: list[dict], window):
        lo, hi = window if window is not None else ((None, None), (None, None))
        self.polys = [q for q in ((_clip_poly(lp["p2"], lo, hi) if window is not None else lp["p2"]) for lp in loops)
                      if len(q) >= 3]
        self.area = region_area(loops, window)[0]
        if self.polys:
            closed = [np.vstack([q, q[:1]]) for q in self.polys]
            self.A = np.vstack([c[:-1] for c in closed])
            self.B = np.vstack([c[1:] for c in closed])

    def excess(self, P: np.ndarray) -> float:
        """Largest distance from the region of the points P (0 for points inside it)."""
        if not self.polys:
            return np.inf
        n_in = np.zeros(len(P), int)
        for q in self.polys:
            n_in += MPath(q).contains_points(P, radius=0.0)
        out = P[n_in % 2 == 0]
        return float(_seg_dist(out, self.A, self.B).max()) if len(out) else 0.0


def _densify(p: np.ndarray, step: float) -> np.ndarray:
    q = np.vstack([p, p[:1]]) if not np.allclose(p[0], p[-1]) else p
    pts = [q[:-1]]
    for a, b in zip(q[:-1], q[1:]):
        n = int(np.linalg.norm(b - a) / step)
        if n > 0:
            t = (np.arange(1, n + 1) / (n + 1))[:, None]
            pts.append(a + t * (b - a))
    return np.vstack(pts)


def hull_section(h: trimesh.Trimesh, axis: int, x: float) -> np.ndarray | None:
    """The cross-section of a convex mesh on {coord[axis] = x} as a convex polygon (N x 2, counter-clockwise), from
    the crossings of its edges with the plane (faster than a general mesh section)."""
    V = np.asarray(h.vertices)
    E = np.asarray(h.edges_unique)
    a, b = V[E[:, 0]], V[E[:, 1]]
    da, db = a[:, axis] - x, b[:, axis] - x
    cross = (da * db) < 0.0
    t = (da[cross] / (da[cross] - db[cross]))[:, None]
    P = a[cross] + t * (b[cross] - a[cross])
    P = np.vstack([P, V[np.abs(V[:, axis] - x) < 1e-12]])
    i, j = _lateral(axis)
    q = P[:, [i, j]]
    if len(q) < 3:
        return None
    try:
        from scipy.spatial import ConvexHull

        hv = ConvexHull(q).vertices
    except Exception:  # noqa: BLE001 - degenerate section
        return None
    return q[hv]


def convex_pieces(mesh: trimesh.Trimesh, axis: int, x0: float, x1: float, window=None, tol: float = 0.02 * MM,
                  grid: float = 0.25 * MM, fallback: list[trimesh.Trimesh] | None = None) -> list[trimesh.Trimesh]:
    """Convex pieces of the part of ``mesh`` between {coord[axis] = x0} and {= x1}, inside ``window`` (the lateral
    box ((lo_i, lo_j), (hi_i, hi_j)) in the two other axes, or None): slabs grown greedily while the hull of the
    part inside the slab leaves the part by at most ``tol`` in every cross-section (through a vertex of the mesh,
    on a ``grid`` raster, and at the slab's middle): its outline within ``tol`` of the part's, and its area within
    ``tol`` x its perimeter of the part's (a void inside the window).  Where even the thinnest slab is not convex
    (a cross-section with a re-entrant corner), the ``fallback`` pieces (convex pieces of the whole part, e.g.
    CoACD's) are cut to that range instead; without a fallback that range is left out."""
    v = np.asarray(mesh.vertices)[:, axis]
    gap = grid / 5.0                              # mesh-vertex stations closer than this are merged
    xs = [x0]
    for x in np.unique(np.round(np.concatenate([v[(v > x0) & (v < x1)], np.arange(x0, x1, grid)]), 7)):
        if x - xs[-1] >= gap:
            xs.append(float(x))
    if x1 - xs[-1] < gap and len(xs) > 1:
        xs.pop()
    xs.append(x1)
    xs = np.asarray(xs)
    eps = 2e-6
    regions: dict[float, _Region] = {}

    def region(x: float) -> _Region:
        x = round(float(x), 7)
        if x not in regions:
            regions[x] = _Region(section(mesh, axis, x), window)
        return regions[x]

    samples = np.unique(np.round(np.clip(np.concatenate([xs - eps, xs + eps]), x0 + eps, x1 - eps), 7))
    step = max(tol, 0.05 * MM)

    def ok(a: float, b: float) -> trimesh.Trimesh | None:
        h = region_hull(mesh, *_box3(axis, a, b, window))
        if h is None:
            return None
        inner = samples[(samples > a) & (samples < b)]
        for x in np.concatenate([[0.5 * (a + b)], inner]):
            r = region(x)
            if r.area <= 0.0:
                return None
            hl = hull_section(h, axis, float(x))
            if hl is None:
                return None
            ha, hp = _area_perim(hl)
            if ha - r.area > tol * hp:           # the hull spans a void inside the window (a pocket on its edge)
                return None
            if r.excess(_densify(hl, step)) > tol:
                return None
        return h

    # slab ends at the stations: mesh-vertex coordinates (where the section's shape can change) and the raster
    ends = xs
    pieces, failed, i = [], [], 0
    while i < len(ends) - 1:
        best, h_best = i + 1, ok(ends[i], ends[i + 1])
        if h_best is not None:
            step_n = 1
            while True:                              # gallop, then bisect back to the last good end
                j = min(len(ends) - 1, best + step_n)
                if j == best:
                    break
                h = ok(ends[i], ends[j])
                if h is None:
                    lo_j, hi_j = best, j
                    while hi_j - lo_j > 1:
                        mid = (lo_j + hi_j) // 2
                        hm = ok(ends[i], ends[mid])
                        if hm is None:
                            hi_j = mid
                        else:
                            lo_j, h_best = mid, hm
                    best = lo_j
                    break
                best, h_best = j, h
                step_n *= 2
        if h_best is not None:
            pieces.append(h_best)
        elif failed and failed[-1][1] == ends[i]:
            failed[-1][1] = ends[best]
        else:
            failed.append([ends[i], ends[best]])
        i = best
    for a, b in failed if fallback is not None else ():
        for fp in fallback:
            h = region_hull(fp, *_box3(axis, a, b, window))
            if h is not None:
                pieces.append(h)
    return pieces


#: Genesis decimates a collision mesh above 500 faces at load (``fast_simplification``, aggressiveness 2), which
#: moves these hulls both ways, by 0.02-0.03 mm on block 2's round ground pin and the USB jaws, 0.04-0.07 mm on the
#: grips and 0.2-0.45 mm on the 4000-face ones (left at 600 faces): every mesh piece is reduced to this many faces
MAX_FACES = 500


def reduce_hull(h: trimesh.Trimesh, max_faces: int = MAX_FACES) -> tuple[trimesh.Trimesh, float]:
    """The convex hull of ``h`` with at most ``max_faces`` triangles: an inner approximation by farthest-point
    insertion (start from the extreme points, add the hull vertex farthest outside the current hull while the
    triangle count stays within ``max_faces``).  Returns the hull and its deviation [m]: the largest distance of a
    vertex of ``h``'s hull outside it (0 when ``h``'s hull is small enough already), computed in millimetres
    (``trimesh``'s closest-point query snaps to vertices on sub-millimetre triangles in metres, see :func:`bulge`)."""
    from scipy.spatial import ConvexHull

    full = h.convex_hull
    if len(full.faces) <= max_faces:
        return full, 0.0
    V = np.asarray(full.vertices, float) / MM               # millimetres: qhull's tolerances are absolute
    dirs = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])
    idx = list(dict.fromkeys(int(np.argmax(V @ d)) for d in dirs))
    while True:
        hull = ConvexHull(V[idx])
        dist = (V @ hull.equations[:, :3].T + hull.equations[:, 3]).max(axis=1)
        k = int(np.argmax(dist))
        if dist[k] <= 1e-9 or 2 * (len(hull.vertices) + 1) - 4 > max_faces:
            break
        idx.append(k)
    red = trimesh.convex.convex_hull(V[idx])
    out = dist > 1e-9
    err = 0.0
    if out.any():
        _, d, _ = trimesh.proximity.closest_point(red, V[out])
        err = float(d.max())
    red.apply_scale(MM)
    return red, err * MM


def as_shape(h: trimesh.Trimesh, name: str | None = None, mu: float | None = None, box_tol: float = 1e-6) -> dict:
    """A parts-module shape (``parts/__init__.py``) for a convex piece: a box if it is an axis-aligned box, else its
    hull reduced to :data:`MAX_FACES` (:func:`reduce_hull`; the deviation is recorded as ``"reduced_mm"``)."""
    lo, hi = h.bounds
    ext = hi - lo
    box_vol = float(np.prod(ext))
    corners_ok = np.all(np.min(np.abs(h.vertices[:, None, :] - np.stack([lo, hi])[None]), axis=1) < box_tol)
    if corners_ok and abs(h.volume - box_vol) < 1e-3 * box_vol:
        sh = {"box": tuple(float(e) for e in ext), "pos": tuple(float(c) for c in 0.5 * (lo + hi))}
    else:
        red, err = reduce_hull(h)
        sh = {"mesh": red}
        if err > 0.0:
            sh["reduced_mm"] = round(err / MM, 5)
    if name:
        sh["name"] = name
    if mu is not None:
        sh["mu"] = mu
    return sh


def shape_mesh(sh: dict) -> trimesh.Trimesh:
    """The trimesh of a parts-module shape (CAD frame): for coverage checks and plots."""
    if "mesh" in sh:
        return sh["mesh"].convex_hull
    T = np.eye(4)
    T[:3, 3] = sh.get("pos", (0.0, 0.0, 0.0))
    if sh.get("quat") is not None:
        T[:3, :3] = trimesh.transformations.quaternion_matrix(sh["quat"])[:3, :3]
    if "box" in sh:
        return trimesh.creation.box(sh["box"], T)
    if "cylinder" in sh:
        r, L = sh["cylinder"]
        return trimesh.creation.cylinder(radius=r, height=L, transform=T, sections=48)
    return trimesh.creation.icosphere(subdivisions=3, radius=sh["sphere"]).apply_transform(T)


def winding(mesh: trimesh.Trimesh, pts: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """Generalised winding number of a closed ``mesh`` at ``pts`` (1 inside, 0 outside): a robust inside test
    (``trimesh``'s ray-based ``contains`` misjudges points close to edges, which shows as false bulges)."""
    T = np.asarray(mesh.vertices, float)[np.asarray(mesh.faces)]
    out = np.empty(len(pts))
    for k in range(0, len(pts), chunk):
        p = np.asarray(pts[k:k + chunk], float)
        a, b, c = (T[None, :, i, :] - p[:, None, :] for i in range(3))
        la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
        num = np.einsum("pfi,pfi->pf", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("pfi,pfi->pf", a, b) * lc + np.einsum("pfi,pfi->pf", a, c) * lb
               + np.einsum("pfi,pfi->pf", b, c) * la)
        out[k:k + chunk] = np.arctan2(num, den).sum(axis=1) / (2.0 * np.pi)
    return out


def bulge(mesh: trimesh.Trimesh, piece: trimesh.Trimesh, n: int = 4000, seed: int = 0) -> float:
    """How far [m] a convex piece leaves the part: the largest distance from ``mesh`` of a point of the piece's
    surface (samples and vertices) that lies outside it.  Computed in millimetres: ``trimesh``'s closest-point
    query uses absolute tolerances and snaps to a vertex on sub-millimetre triangles in metres."""
    pts, _ = trimesh.sample.sample_surface(piece, n, seed=seed)
    pts = np.vstack([pts, piece.vertices]) / MM
    m = mesh.copy()
    m.apply_scale(1.0 / MM)
    out = winding(m, pts) < 0.5
    if not out.any():
        return 0.0
    _, d, _ = trimesh.proximity.closest_point(m, pts[out])
    return float(d.max()) * MM


# ── the free plugs ─────────────────────────────────────────────────────────────────────────────────────────────────
#: tolerance of the plug pieces where they meet the slot (blades, USB plug) and elsewhere (the grip bodies)
TOL_CONTACT = 0.02 * MM
TOL_BODY = 0.25 * MM


def prong_base(mesh: trimesh.Trimesh, max_prong_area: float = 40e-6) -> tuple[float, float]:
    """(x of the prong base, x of the tips) of a charger whose prongs point +x in its CAD frame: the base is the
    first cross-section, coming from the tips, whose largest loop exceeds ``max_prong_area`` (a body face or a prong
    plateau)."""
    x_tip = float(mesh.bounds[1][0])
    lo, hi = float(mesh.bounds[0][0]), x_tip
    xs = np.arange(x_tip - 0.5 * MM, lo, -0.05 * MM)
    base = None
    for x in xs:
        if max((lp["area"] for lp in section(mesh, 0, float(x))), default=0.0) > max_prong_area:
            base = float(x)
            break
    assert base is not None, "no prong base found"
    # refine to the body face: the x of the mesh vertices just above the coarse estimate
    v = np.asarray(mesh.vertices)[:, 0]
    cand = np.sort(v[(v >= base - 1e-9) & (v <= base + 0.06 * MM)])
    return (float(cand[-1]) if len(cand) else base), x_tip


def prong_windows(mesh: trimesh.Trimesh, x_base: float, pad: float = 0.6 * MM) -> list[dict]:
    """The prongs of a charger as lateral windows (y, z): the bounds of each connected piece of the surface beyond
    the prong base (over the prong's whole length: a blade may widen toward its tip), padded by ``pad`` and kept
    apart at the midline between neighbours."""
    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.faces)
    fx = V[F][:, :, 0]
    keep = (fx.min(axis=1) >= x_base - 1e-6) & (fx.max(axis=1) > x_base + 1e-6)     # faces beyond the base face
    sub = trimesh.Trimesh(V, F[keep], process=False)
    sub.remove_unreferenced_vertices()
    out = []
    for comp in sub.split(only_watertight=False):
        lo, hi = comp.bounds[0][1:], comp.bounds[1][1:]
        if comp.bounds[1][0] - comp.bounds[0][0] < 1.0 * MM:
            continue
        out.append({"lo": lo - pad, "hi": hi + pad, "center": 0.5 * (lo + hi), "size": hi - lo,
                    "x_tip": float(comp.bounds[1][0])})
    # windows must not overlap: shrink toward each other at the midline
    for a in out:
        for b in out:
            if a is b:
                continue
            for k in (0, 1):
                if a["center"][k] < b["center"][k] and a["hi"][k] > b["lo"][k] and not (
                        a["hi"][1 - k] < b["lo"][1 - k] or b["hi"][1 - k] < a["lo"][1 - k]):
                    mid = 0.5 * (a["center"][k] + a["size"][k] / 2 + b["center"][k] - b["size"][k] / 2)
                    a["hi"][k] = min(a["hi"][k], mid)
                    b["lo"][k] = max(b["lo"][k], mid)
    return out


#: bump when a shape builder changes (invalidates its cache entries)
SHAPES_VERSION = {"charger": 8, "usb": 9}


def coacd_pieces(part) -> list[trimesh.Trimesh]:
    """CoACD pieces of the whole part with ``rigid.py``'s default settings (cached by ``collision.decompose``): the
    fallback where a grip body's cross-section is not convex."""
    from .. import collision

    return collision.decompose(part.mesh(), part.sha256, collision.Decomp(threshold=0.02, max_hulls=32))


def cached_shapes(part, kind: str, build) -> list[dict]:
    """``build(part)`` (a list of parts-module shapes without "mu"), cached in ``collision.CACHE`` by the part's
    SHA-256, ``kind`` and :data:`SHAPES_VERSION` (a block with a round pin takes a minute to cut)."""
    import hashlib
    import json

    from .. import collision

    tag = [part.sha256, kind, SHAPES_VERSION[kind], TOL_CONTACT, TOL_BODY]
    key = hashlib.sha256(json.dumps(tag).encode()).hexdigest()
    path = collision.CACHE / f"insertion_{key[:20]}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        out = []
        for i, sh in enumerate(meta):
            if sh["type"] == "mesh":
                out.append({"name": sh["name"], "mesh": trimesh.Trimesh(z[f"v{i}"], z[f"f{i}"], process=False)})
                if "reduced_mm" in sh:
                    out[-1]["reduced_mm"] = sh["reduced_mm"]
            else:
                out.append({"name": sh["name"], "box": tuple(sh["box"]), "pos": tuple(sh["pos"])})
        return out
    shapes = build(part)
    meta, arrays = [], {}
    for i, sh in enumerate(shapes):
        if "mesh" in sh:
            meta.append({"type": "mesh", "name": sh["name"]})
            if "reduced_mm" in sh:
                meta[-1]["reduced_mm"] = sh["reduced_mm"]
            arrays[f"v{i}"] = np.asarray(sh["mesh"].vertices)
            arrays[f"f{i}"] = np.asarray(sh["mesh"].faces)
        else:
            meta.append({"type": "box", "name": sh["name"], "box": list(sh["box"]), "pos": list(sh["pos"])})
    collision.CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **arrays)
    tmp.replace(path)
    return shapes


def _with_mu(shapes: list[dict], mu: float | None) -> list[dict]:
    return [dict(sh, mu=mu) if mu is not None else dict(sh) for sh in shapes]


def charger_shapes(part, mu: float | None = None) -> list[dict]:
    """Collision of a charging block (prongs +x in its CAD frame): every prong to TOL_CONTACT, the body to TOL_BODY
    (CoACD where its cross-section is not convex).  Pieces over 500 faces are reduced (:func:`reduce_hull`: 0.003 mm
    on block 2's round ground pin, at most 0.066 mm on the grips) so that Genesis does not decimate them."""
    return _with_mu(cached_shapes(part, "charger", _charger_shapes), mu)


def _charger_shapes(part) -> list[dict]:
    m = part.mesh()
    x_base, x_tip = prong_base(m)
    shapes = []
    for k, w in enumerate(sorted(prong_windows(m, x_base), key=lambda w: (w["center"][0], w["center"][1]))):
        win = (tuple(w["lo"]), tuple(w["hi"]))
        for i, h in enumerate(convex_pieces(m, 0, x_base + 1e-6, w["x_tip"] + 1e-6, win, tol=TOL_CONTACT)):
            shapes.append(as_shape(h, name=f"{part.name}_prong{k}_{i:02d}"))
    for i, h in enumerate(convex_pieces(m, 0, float(m.bounds[0][0]) - 1e-6, x_base, None, tol=TOL_BODY,
                                        grid=0.5 * MM, fallback=coacd_pieces(part))):
        shapes.append(as_shape(h, name=f"{part.name}_body_{i:02d}"))
    return shapes


def usb_plug_frame(mesh: trimesh.Trimesh) -> dict:
    """The USB plug of a stick (plug along +x in its CAD frame): tip, the tube's outer section and its channel, and
    where the channel ends (the plug's open length)."""
    x_tip = float(mesh.bounds[1][0])
    loops = section(mesh, 0, x_tip - 2.0 * MM)
    outer = max((lp for lp in loops if lp["depth"] == 0), key=lambda lp: lp["area"])
    holes = [lp for lp in loops if lp["depth"] == 1]
    assert len(holes) == 1, "USB plug: expected one channel"
    ch = holes[0]
    x = x_tip - 2.0 * MM
    while x > mesh.bounds[0][0] and any(lp["depth"] == 1 for lp in section(mesh, 0, x - 0.1 * MM)):
        x -= 0.1 * MM
    # the shoulder: where the outer section grows past the plug's (sticks 1-3); stick 4 has none
    xs = x_tip - 2.0 * MM
    shoulder = None
    while xs > mesh.bounds[0][0] + 0.1 * MM:
        ls = [lp for lp in section(mesh, 0, xs) if lp["depth"] == 0]
        if ls and max(lp["area"] for lp in ls) > 1.2 * outer["area"]:
            shoulder = xs
            break
        xs -= 0.05 * MM
    return {"x_tip": x_tip, "outer_lo": outer["lo"], "outer_hi": outer["hi"], "ch_lo": ch["lo"], "ch_hi": ch["hi"],
            "channel": simplify(ch["p2"]), "x_channel_end": float(x),
            "x_shoulder": None if shoulder is None else float(shoulder)}


def simplify(p: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """A closed polygon (N x 2) without its collinear and repeated points."""
    q = p[:-1] if np.allclose(p[0], p[-1]) else p
    keep = True
    while keep and len(q) > 3:
        keep = False
        for k in range(len(q)):
            a, b, c = q[k - 1], q[k], q[(k + 1) % len(q)]
            ab, ac = b - a, c - a
            if np.linalg.norm(ab) < tol or abs(ab[0] * ac[1] - ab[1] * ac[0]) / max(np.linalg.norm(ac), 1e-12) < tol:
                q = np.delete(q, k, axis=0)
                keep = True
                break
    return q


def _hline(poly: np.ndarray, z: float) -> tuple[float, float]:
    """(min, max) of the first coordinate where a closed polygon's boundary crosses {second coordinate = z}."""
    xs = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        if (a[1] - z) * (b[1] - z) < 0.0:
            xs.append(a[0] + (z - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
    return min(xs), max(xs)


def usb_wall_windows(f: dict, e: float = 0.3 * MM) -> dict:
    """Lateral windows (y, z) of the USB plug's tube, each holding one convex piece of its cross-section: the walls
    above and below the channel, and per side of the channel one window per straight run of its side (the channel
    is a hexagon, its corners on the thick-wall side chamfered at 45 deg, like the slot's key)."""
    (ylo, zlo), (yhi, zhi) = f["outer_lo"], f["outer_hi"]
    (cyl, czl), (cyh, czh) = f["ch_lo"], f["ch_hi"]
    ch = f["channel"]
    thick_low = (czl - zlo) > (zhi - czh)
    out = {("thick" if thick_low else "thin"): ((ylo - e, zlo - e), (yhi + e, czl)),
           ("thin" if thick_low else "thick"): ((ylo - e, czh), (yhi + e, zhi + e))}
    levels = []
    for z in np.sort(ch[:, 1]):              # the channel's corner heights (CAD float32: cluster within 0.1 um)
        if not levels or z - levels[-1] > 1e-7:
            levels.append(float(z))
    for k, (za, zb) in enumerate(zip(levels[:-1], levels[1:])):
        d = 1e-3 * (zb - za)
        (l0, r0), (l1, r1) = _hline(ch, za + d), _hline(ch, zb - d)
        out[f"side_neg{k}"] = ((ylo - e, float(za)), (max(l0, l1), float(zb)))
        out[f"side_pos{k}"] = ((min(r0, r1), float(za)), (yhi + e, float(zb)))
    return out


def usb_shapes(part, mu: float | None = None) -> list[dict]:
    """Collision of a USB stick (plug +x in its CAD frame): the plug's tube as four walls to TOL_CONTACT (the
    channel takes the slot's key), the grip body to TOL_BODY (CoACD where its cross-section is not convex).  Grip
    pieces over 500 faces are reduced (:func:`reduce_hull`, at most 0.055 mm) so that Genesis does not decimate
    them; the walls have 43-72 faces."""
    return _with_mu(cached_shapes(part, "usb", _usb_shapes), mu)


def _usb_shapes(part) -> list[dict]:
    m = part.mesh()
    f = usb_plug_frame(m)
    (ylo, zlo), (yhi, zhi) = f["outer_lo"], f["outer_hi"]
    x_end, x_sh = f["x_channel_end"], f["x_shoulder"]
    # the tube's walls run from the tip to where the channel ends or to the shoulder, whichever comes first
    x_w0 = x_end if (x_sh is None or x_end > x_sh) else x_sh
    walls = usb_wall_windows(f)
    shapes = []
    for wn, win in walls.items():
        for i, h in enumerate(convex_pieces(m, 0, x_w0 + 1e-6, f["x_tip"] + 1e-6, win, tol=TOL_CONTACT)):
            shapes.append(as_shape(h, name=f"{part.name}_plug_{wn}_{i:02d}"))
    # behind the walls: the grip body (stick 4: the rest of its flat bar); a body with a through hole (stick 4's
    # key-ring loop) is cut at its mid-plane over the length of the loop
    x0 = float(m.bounds[0][0]) - 1e-6
    split = [x for x in np.arange(x0 + 0.25 * MM, x_w0, 0.25 * MM)
             if len([lp for lp in section(m, 0, float(x)) if lp["depth"] == 0]) > 1]
    regions = []
    if split:
        xr = min(x_w0, max(split) + 1.0 * MM)
        yc = 0.5 * (ylo + yhi)
        regions += [(xr, x_w0, None), (x0, xr, ((-1.0, -1.0), (yc, 1.0))), (x0, xr, ((yc, -1.0), (1.0, 1.0)))]
    else:
        regions.append((x0, x_w0, None))
    k = 0
    for a, b, win in regions:
        if b - a < 1e-5:
            continue
        for h in convex_pieces(m, 0, a, b, win, tol=TOL_BODY, grid=0.5 * MM, fallback=coacd_pieces(part)):
            shapes.append(as_shape(h, name=f"{part.name}_body_{k:02d}"))
            k += 1
    return shapes


# ── static primitives of the receptacles (outlet face plate, USB mouth) ───────────────────────────────────────────────
def box_shape(lo, hi, name: str) -> dict:
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return {"box": tuple((hi - lo).tolist()), "pos": tuple((0.5 * (lo + hi)).tolist()), "name": name}


def rounded_box(lo, hi, rounded: set, r: float, n_arc: int = 6) -> trimesh.Trimesh:
    """The box [lo, hi] with its top edges on the sides in ``rounded`` (a subset of {"-x", "+x", "-y", "+y"})
    rounded with radius ``r`` (an entry round: convex, so one hull)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts = [[x, y, lo[2]] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    th = np.linspace(0.0, 0.5 * np.pi, n_arc + 1)
    for x, sx in ((lo[0], "-x"), (hi[0], "+x")):
        for y, sy in ((lo[1], "-y"), (hi[1], "+y")):
            ux = (1.0 if sx == "-x" else -1.0) if sx in rounded else 0.0     # inward along x
            uy = (1.0 if sy == "-y" else -1.0) if sy in rounded else 0.0
            if ux == 0.0 and uy == 0.0:
                pts.append([x, y, hi[2]])
                continue
            for a in th:                       # a: angle from the vertical
                for b in (th if (ux and uy) else [0.0]):
                    if ux and uy:              # two rounded edges meet: a sphere octant
                        dx, dy = np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)
                    else:
                        dx, dy = (np.sin(a), 0.0) if ux else (0.0, np.sin(a))
                    pts.append([x + ux * r * (1.0 - dx) if ux else x, y + uy * r * (1.0 - dy) if uy else y,
                                hi[2] - r + r * np.cos(a)])
    return trimesh.convex.convex_hull(np.asarray(pts))


def plate_pieces(xb, yb, holes: list, z0: float, z1: float, r: float, name: str) -> list[dict]:
    """A plate (z0..z1) over the grid of x-breaks ``xb`` and y-breaks ``yb`` with rectangular ``holes`` ((lo, hi) in
    x-y): material cells merged row by row into boxes, the top edges along the holes rounded with radius ``r``."""
    xb, yb = sorted(set(np.round(xb, 9))), sorted(set(np.round(yb, 9)))
    nx, ny = len(xb) - 1, len(yb) - 1

    def is_hole(i, j):
        if not (0 <= i < nx and 0 <= j < ny):
            return False
        c = (0.5 * (xb[i] + xb[i + 1]), 0.5 * (yb[j] + yb[j + 1]))
        return any(lo[0] <= c[0] <= hi[0] and lo[1] <= c[1] <= hi[1] for lo, hi in holes)

    out = []
    for j in range(ny):
        runs, cur = [], None
        for i in range(nx):
            if is_hole(i, j):
                cur = None
                continue
            rnd = {s for s, (di, dj) in {"-x": (-1, 0), "+x": (1, 0), "-y": (0, -1), "+y": (0, 1)}.items()
                   if is_hole(i + di, j + dj)}
            ry = rnd & {"-y", "+y"}
            if cur is not None and cur["ry"] == ry and "+x" not in cur["last"] and "-x" not in rnd:
                cur["i1"], cur["last"] = i, rnd
            else:
                cur = {"i0": i, "i1": i, "ry": ry, "first": rnd, "last": rnd}
                runs.append(cur)
        for k, run in enumerate(runs):
            lo, hi = (xb[run["i0"]], yb[j], z0), (xb[run["i1"] + 1], yb[j + 1], z1)
            rnd = run["ry"] | (run["first"] & {"-x"}) | (run["last"] & {"+x"})
            nm = f"{name}_{j}_{k}"
            if rnd and r > 0.0:
                out.append({"mesh": rounded_box(lo, hi, rnd, r), "name": nm})
            else:
                out.append(box_shape(lo, hi, nm))
    return out


def prism(poly2: np.ndarray, z0: float, z1: float) -> trimesh.Trimesh:
    """The convex prism of a convex polygon (x-y) between z0 and z1."""
    P = np.asarray(poly2, float)
    return trimesh.convex.convex_hull(np.vstack([np.c_[P, np.full(len(P), z0)], np.c_[P, np.full(len(P), z1)]]))


def round_hole_fill(xc: float, yc: float, r: float, lo, hi, angles: tuple[float, float], k: int = 4) -> list:
    """Convex polygons (x-y) filling the box [lo, hi] outside the disc (xc, yc, r) between two polar angles
    (degrees): ``k`` wedges per quarter turn, each bounded by a tangent of the disc, so the hole they leave is the
    circumscribed polygon of the circle (never smaller than the CAD's hole)."""
    a0, a1 = np.radians(angles)
    n = max(1, int(round(k * (a1 - a0) / (0.5 * np.pi))))
    ts = np.linspace(a0, a1, n + 1)
    d = 0.5 * (ts[1] - ts[0])
    R = r / np.cos(d)
    big = 10.0 * float(np.max(np.asarray(hi) - np.asarray(lo)))
    out = []
    for ta, tb in zip(ts[:-1], ts[1:]):
        pts = [(xc + R * np.cos(t), yc + R * np.sin(t)) for t in (ta, tb)]
        pts += [(xc + big * np.cos(t), yc + big * np.sin(t)) for t in (ta, tb)]
        poly = np.asarray(pts)
        # order the quadrilateral (two near points, two far points) counter-clockwise and clip it to the box
        c = poly.mean(axis=0)
        poly = poly[np.argsort(np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0]))]
        q = _clip_poly(poly, tuple(lo), tuple(hi))
        if len(q) >= 3 and _area_perim(q)[0] > 1e-12:
            out.append(q)
    return out
