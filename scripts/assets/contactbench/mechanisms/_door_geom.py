"""Geometry helpers shared by the door-family ports (``lock_module``, ``door``): convex hulls and prisms measured on
the CAD for the clearance-critical features (bolts, keyway, strike pockets), and composite inertials.

Every helper works in metres in the frame of the mesh it is given (a part's CAD frame).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import trimesh

from .. import mjcf

MM = 1e-3


def slab_hull(mesh: trimesh.Trimesh, axis: int, lo: float = -np.inf, hi: float = np.inf) -> trimesh.Trimesh:
    """Convex hull of the part of ``mesh`` with ``lo <= coordinate[axis] <= hi``: the vertices inside the slab plus
    the section polylines at its cutting planes, so the hull is exact when that part of the mesh is convex (a
    bolt), whatever the triangulation (a long side face has no vertex at the cut)."""
    v = np.asarray(mesh.vertices)
    pts = [v[(v[:, axis] >= lo) & (v[:, axis] <= hi)]]
    for c in (lo, hi):
        if not np.isfinite(c):
            continue
        n = np.zeros(3)
        n[axis] = 1.0
        o = np.zeros(3)
        o[axis] = c
        s = mesh.section(plane_origin=o, plane_normal=n)
        if s is not None:
            pts.append(np.asarray(s.vertices))
    return trimesh.convex.convex_hull(np.vstack(pts))


def clip_convex(poly: np.ndarray, halfplanes) -> np.ndarray:
    """Sutherland-Hodgman: the convex polygon ``poly`` (N x 2, counter-clockwise) cut by half-planes
    ``(a, b, c)`` meaning ``a x + b y <= c``."""
    out = np.asarray(poly, float)
    for a, b, c in halfplanes:
        if len(out) == 0:
            break
        res = []
        n = len(out)
        for i in range(n):
            p, q = out[i], out[(i + 1) % n]
            fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
            if fp <= 0:
                res.append(p)
            if fp * fq < 0:
                t = fp / (fp - fq)
                res.append(p + t * (q - p))
        out = np.asarray(res)
    return out


def disc(radius: float, n: int = 96) -> np.ndarray:
    """Inscribed regular n-gon of a circle (counter-clockwise), vertices on the circle."""
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([radius * np.cos(a), radius * np.sin(a)])


def prism(poly: np.ndarray, z0: float, z1: float) -> trimesh.Trimesh:
    """A convex polygon (x, y) extruded over z0..z1, as a convex mesh."""
    poly = np.asarray(poly, float)
    pts = np.vstack([np.column_stack([poly, np.full(len(poly), z0)]), np.column_stack([poly, np.full(len(poly), z1)])])
    return trimesh.convex.convex_hull(pts)


def transform(mesh: trimesh.Trimesh, T: np.ndarray) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_transform(T)
    return m


def T(xyz=(0.0, 0.0, 0.0), R=None) -> np.ndarray:
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = np.asarray(R, float)
    M[:3, 3] = np.asarray(xyz, float)
    return M


def composite_inertial(el: ET.Element, parts: list[tuple[trimesh.Trimesh, float]], min_inertia: float = 1e-9) -> dict:
    """Inertial of a body made of several printed parts (body frame), each at its own print mass (uniform density
    per part), so the COM follows the parts' masses and not their volumes (``mjcf.inertial`` takes one density)."""
    M = float(sum(m for _, m in parts))
    coms, inertias = [], []
    for mesh, m in parts:
        mesh = mesh if mesh.is_volume else mesh.convex_hull
        coms.append(np.asarray(mesh.center_mass))
        inertias.append(np.asarray(mesh.moment_inertia) * (m / mesh.mass))
    com = sum(m * c for (_, m), c in zip(parts, coms, strict=True)) / M
    inertia = np.zeros((3, 3))
    for (_, m), c, I in zip(parts, coms, inertias, strict=True):
        d = c - com
        inertia += I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    inertia = 0.5 * (inertia + inertia.T)
    w = np.linalg.eigvalsh(inertia)
    if w.min() < min_inertia:
        inertia += (min_inertia - w.min()) * np.eye(3)
    ET.SubElement(el, "inertial", pos=mjcf.fmt(com), mass=f"{M:.7g}",
                  fullinertia=mjcf.fmt([inertia[0, 0], inertia[1, 1], inertia[2, 2],
                                        inertia[0, 1], inertia[0, 2], inertia[1, 2]]))
    return {"mass": M, "com": com.tolist(), "inertia_diag": np.diag(inertia).tolist()}


_WRITTEN: set = set()


def reset_written() -> None:
    """Forget which meshes this process wrote (``mesh_geom`` rewrites each file once per build)."""
    _WRITTEN.clear()


def mesh_geom(model: mjcf.Model, el: ET.Element, cache, name: str, mesh: trimesh.Trimesh, file: str, mu: float,
              pos=None, quat=None, **extra) -> ET.Element:
    """A convex collision mesh (``meshes/collision/<file>``, written once per process, so a rebuild never keeps a
    stale file) as a collision geom on ``el``."""
    path = cache.dir / "meshes" / "collision" / file
    if path.resolve() not in _WRITTEN or not path.exists():
        mjcf.export_mesh(mesh, path)
        _WRITTEN.add(path.resolve())
    mname = model.mesh(f"c_{file.replace('/', '_').rsplit('.', 1)[0]}", f"collision/{file}")
    return mjcf.collision_geom(el, name, mu, mesh=mname, pos=pos, quat=quat, **extra)


def remove_geoms(model: mjcf.Model, body: ET.Element, pred) -> list[str]:
    """Remove the geoms of ``body`` (not its children) for which ``pred(geom)`` holds, and the mesh assets only they
    used; returns the removed geom names."""
    gone = [g for g in body.findall("geom") if pred(g)]
    meshes = {g.get("mesh") for g in gone if g.get("mesh")}
    for g in gone:
        body.remove(g)
    still = {g.get("mesh") for g in model.root.iter("geom") if g.get("mesh")}
    for a in list(model.asset.findall("mesh")):
        if a.get("name") in meshes and a.get("name") not in still:
            model.asset.remove(a)
            model._meshes.discard(a.get("name"))
    return [g.get("name") for g in gone]
