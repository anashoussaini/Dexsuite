"""Mesh crops, convex hulls and 2D profiles for the Ethernet plug-and-slot builder (``mechanisms/ethernet.py``).

The DexSuite environment has no shapely, which trimesh needs to slice meshes, so this module clips meshes by
half-spaces itself (Sutherland-Hodgman per triangle).  Crops stay open (uncapped): the convex hull of an open crop is
the hull of the crop, and MuJoCo draws open meshes.  Everything is in the kit's CAD frame, metres.

    clip(mesh, [(origin, normal), ...])     the part of ``mesh`` on the normal side of every plane (open)
    hull(mesh, planes, max_faces)           convex hull of that crop (a collision piece), within Genesis's
                                            face budget (reduced inside the exact hull if needed)
    bulge(hull, part)                       how far the hull leaves the part (0 for a convex crop)
    section(hull, x)                        the hull's YZ section at x, a convex polygon (counter-clockwise)
    overlap(P, Q)                           do two convex polygons overlap (separating-axis test)
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

#: points within TOL [m] of a cut plane count as on its kept side.  The CAD's faces lie on round coordinates, so a
#: cut that must keep or drop such a face is offset from it explicitly (1 um, ``ethernet.D``) by the caller.
TOL = 1e-10
#: Genesis 0.4.3 decimates a collision mesh of more than 500 faces (fast_simplification, which can move vertices
#: outward) when it loads the file (``Mesh.decimate``): hulls are kept below that here, inside the exact hull
GENESIS_MAX_FACES = 500


def _clip_poly(poly: np.ndarray, o: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: the part of a planar polygon (k, 3) where (p - o).n >= 0."""
    if len(poly) == 0:
        return poly
    d = (poly - o) @ n
    inside = d >= -TOL
    out = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        a, b, da, db = poly[i], poly[j], d[i], d[j]
        if inside[i]:
            out.append(a)
        if inside[i] != inside[j]:
            t = da / (da - db)
            out.append(a + t * (b - a))
    return np.asarray(out).reshape(-1, 3)


def clip(mesh: trimesh.Trimesh, planes) -> trimesh.Trimesh:
    """The part of ``mesh`` on the positive side of every plane (origin, normal), as an open mesh."""
    planes = [(np.asarray(o, float), np.asarray(n, float) / np.linalg.norm(n)) for o, n in planes]
    tris = mesh.vertices[mesh.faces]
    keep = np.ones(len(tris), bool)
    for o, n in planes:
        keep &= ~np.all((tris - o) @ n < -TOL, axis=1)           # drop triangles entirely outside
    verts, faces = [], []
    n_v = 0
    for tri in tris[keep]:
        poly = tri
        for o, n in planes:
            poly = _clip_poly(poly, o, n)
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue
        verts.append(poly)
        faces += [(n_v, n_v + k, n_v + k + 1) for k in range(1, len(poly) - 1)]
        n_v += len(poly)
    if not verts:
        return trimesh.Trimesh()
    out = trimesh.Trimesh(np.vstack(verts), np.asarray(faces), process=False)
    out.merge_vertices(digits_vertex=9)
    out.update_faces(out.nondegenerate_faces(height=1e-12))
    out.remove_unreferenced_vertices()
    return out


def hull(mesh: trimesh.Trimesh, planes=(), max_faces: int = GENESIS_MAX_FACES - 10) -> trimesh.Trimesh:
    """Convex hull of the crop of ``mesh`` by ``planes``, with at most ``max_faces`` faces.  A hull above the budget
    (rounded edges finely tessellated) is reduced by merging its nearly coplanar facets in qhull (centrum radius 1,
    2, 4, ... um until it fits) and re-hulling the vertices qhull keeps: a subset of the exact hull's vertices, so the
    result lies inside the exact hull.  ``h.metadata``: ``merge_tol_m`` (0 = exact) and ``inward_m`` (how far the
    exact hull's vertices lie outside the reduced one)."""
    crop = clip(mesh, planes) if planes else mesh
    exact = trimesh.convex.convex_hull(crop.vertices)
    h, tol = exact, 0.0
    while len(h.faces) > max_faces:
        tol = 1e-6 if tol == 0.0 else 2.0 * tol
        pts = np.asarray(exact.vertices) * 1e3                   # mm: qhull's tolerances are in the points' units
        ch = ConvexHull(pts, qhull_options=f"Qt C-{tol * 1e3:g}")
        h = trimesh.convex.convex_hull(pts[ch.vertices] * 1e-3)
    h.metadata.update(merge_tol_m=tol, inward_m=hull_deviation(exact, h)[1] if tol else 0.0)
    return h


def bulge(h: trimesh.Trimesh, part: trimesh.Trimesh, n: int = 4000, seed: int = 0) -> float:
    """Largest distance [m] of a point of the hull's surface outside ``part`` (0: the hull lies inside the part, so
    the crop was convex and the hull is exact)."""
    pts, _ = trimesh.sample.sample_surface(h, n, seed=seed)
    pts = np.vstack([pts, h.vertices]) * 1e3
    # in millimetres: trimesh's closest-point query misses points inside mm-sized triangles at metre scale
    part_mm = part.copy()
    part_mm.apply_scale(1e3)
    sd = trimesh.proximity.signed_distance(part_mm, pts)         # > 0 inside the part
    return float(max(0.0, -sd.min())) * 1e-3


def _plane_distance(h: trimesh.Trimesh, pts: np.ndarray) -> np.ndarray:
    """Distance of points outside a convex mesh (0 inside): the largest signed face-plane distance (exact over the
    faces, a slight underestimate near edges and corners)."""
    n = h.face_normals
    d = np.einsum("ij,ij->i", n, h.triangles[:, 0])
    return np.maximum(0.0, (pts @ n.T - d).max(axis=1))


def hull_deviation(exact: trimesh.Trimesh, simple: trimesh.Trimesh) -> tuple[float, float]:
    """(out, in) [m]: how far a simplified hull reaches outside the exact one, and how far the exact hull's vertices
    lie outside the simplified one (what the simplification cut away)."""
    return float(_plane_distance(exact, simple.vertices).max()), float(_plane_distance(simple, exact.vertices).max())


def section(h: trimesh.Trimesh, x: float) -> np.ndarray:
    """YZ section of a convex mesh at x: a convex polygon (k, 2), counter-clockwise; empty if it misses."""
    V = h.vertices
    E = h.edges_unique
    d = V[:, 0] - x
    pts = [V[i, 1:] for i in np.nonzero(np.abs(d) < 1e-12)[0]]
    a, b = E[:, 0], E[:, 1]
    cross = (d[a] * d[b]) < 0.0
    for i, j in E[cross]:
        t = d[i] / (d[i] - d[j])
        pts.append((V[i] + t * (V[j] - V[i]))[1:])
    if len(pts) < 3:
        return np.zeros((0, 2))
    pts = np.asarray(pts)
    try:
        ch = ConvexHull(pts)
    except Exception:                                            # degenerate (a face exactly on the plane)
        return np.zeros((0, 2))
    return pts[ch.vertices]


def overlap(P: np.ndarray, Q: np.ndarray, tol: float = 1e-9) -> bool:
    """Separating-axis test of two convex polygons; ``tol`` [m] of overlap is tolerated (touching is not overlap)."""
    if len(P) < 3 or len(Q) < 3:
        return False
    for poly in (P, Q):
        e = np.roll(poly, -1, axis=0) - poly
        normals = np.stack([e[:, 1], -e[:, 0]], 1)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        for nn in normals:
            p, q = P @ nn, Q @ nn
            if p.max() <= q.min() + tol or q.max() <= p.min() + tol:
                return False
    return True


def rotate_yz(P: np.ndarray, theta: float, pivot) -> np.ndarray:
    """Points (k, 2) in (y, z) turned by the tab's hinge angle ``theta`` about ``pivot`` (positive presses the tab
    toward the plug: a rotation by -theta about +x)."""
    c, s = np.cos(theta), np.sin(theta)
    d = P - np.asarray(pivot)
    return np.stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c], 1) + np.asarray(pivot)


def ray_hits(mesh: trimesh.Trimesh, origin, direction) -> list[float]:
    """Hit coordinates along the ray's dominant axis, sorted [m] (trimesh's pure-numpy ray caster, run in mm)."""
    m = mesh.copy()
    m.apply_scale(1e3)
    loc, _, _ = m.ray.intersects_location([np.asarray(origin, float) * 1e3], [np.asarray(direction, float)])
    k = int(np.argmax(np.abs(direction)))
    return sorted(float(v) * 1e-3 for v in loc[:, k]) if len(loc) else []
