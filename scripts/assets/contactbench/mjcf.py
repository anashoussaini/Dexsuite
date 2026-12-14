"""Small MJCF writer for the ContactBench importer.

Conventions of every file this importer writes (Genesis 0.4.3 reads MJCF through MuJoCo's compiler, then takes the
fields it supports: joint stiffness / damping / armature / frictionloss / limits / solref, geom friction / contype /
conaffinity, equality constraints of type connect / weld / joint):

* metres, kilograms, radians; the asset's CAD frame is Z up;
* one ``<body>`` per rigid body of the asset, its frame at the centre of the bounding box of its parts in the CAD
  pose (as ContactBench's ``add_rigid``), so the CAD frame sits at ``-origin_cad`` in body coordinates;
* every printed part is drawn by one visual geom (``contype=conaffinity=0``, group 2, the print colour) and collides
  through convex pieces (group 3, invisible) or primitives;
* explicit inertials: the parts' solid inertia scaled to the print mass (ContactBench's ``set_body_mass``).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

VISUAL_GROUP, COLLISION_GROUP = "2", "3"
#: contact impedance of every collision geom.  Genesis's default (0.9, 0.95) makes sliding friction soft: a lever
#: pushed at 10 mm/s got 0.14-0.41 of its mu = 0.6 (ContactBench's door-handle probe); 0.99 reproduces ContactBench's
#: curves within 2 % at dt 0.5-2 ms, 0.999 is ill-conditioned (force spikes).  A contact takes the mean of its two
#: geoms' values, so a task sets the robot's finger geoms to the same (``dexsuite.utils.contactbench.stiffen``).
SOLIMP = "0.99 0.99 0.001 0.5 2"
#: ``gs.morphs.MJCF(default_armature=0.1)``: the armature Genesis 0.4.3 gives a joint that does not set one.
GENESIS_DEFAULT_ARMATURE = "0.1"


def fmt(x) -> str:
    a = np.atleast_1d(np.asarray(x, dtype=float))
    return " ".join(f"{v:.7g}" if abs(v) >= 1e-12 else "0" for v in a)


def rgba(rgb, alpha: float = 1.0) -> str:
    return fmt([*rgb[:3], alpha])


class Model:
    """An MJCF document under construction."""

    def __init__(self, name: str, meshdir: str = "meshes", gravity: bool = True):
        self.root = ET.Element("mujoco", model=name)
        ET.SubElement(self.root, "compiler", angle="radian", meshdir=meshdir, inertiafromgeom="false",
                      autolimits="true")
        if not gravity:
            ET.SubElement(self.root, "option", gravity="0 0 0")
        self.asset = ET.SubElement(self.root, "asset")
        self.worldbody = ET.SubElement(self.root, "worldbody")
        self._contact = None
        self._equality = None
        self._meshes: set[str] = set()

    def mesh(self, name: str, file: str) -> str:
        if name not in self._meshes:
            ET.SubElement(self.asset, "mesh", name=name, file=file)
            self._meshes.add(name)
        return name

    @property
    def contact(self) -> ET.Element:
        if self._contact is None:
            self._contact = ET.SubElement(self.root, "contact")
        return self._contact

    @property
    def equality(self) -> ET.Element:
        if self._equality is None:
            self._equality = ET.SubElement(self.root, "equality")
        return self._equality

    def exclude(self, body1: str, body2: str) -> None:
        """No contact between the geoms of two bodies of this model (written as contype/conaffinity bits)."""
        self._excludes = getattr(self, "_excludes", set())
        self._excludes.add(frozenset((body1, body2)))

    def _encode_excludes(self) -> None:
        """Write the excluded body pairs as per-body contype / conaffinity bits instead of ``<contact><exclude>``.

        Genesis 0.4.3 turns ``<exclude>`` into bitmasks itself (a z3 search), and it may give a geom that collides
        with nothing else in its model contype = conaffinity = 0, after which it takes that collision geom for a
        visual one and fails to load (``KeyError: 'vmesh'``: the doorknob with a single-hull grip).  Here body ``k``
        gets ``contype = 1 << (k + 1)`` and ``conaffinity`` = bit 0 plus the bits of every body it may touch, so two
        bodies of the model collide iff their pair is not excluded, and anything with MuJoCo's default masks (1, 1)
        still collides with every geom (Genesis ignores the masks between entities anyway: MJCF masks are local)."""
        excludes = getattr(self, "_excludes", set())
        if not excludes:
            return
        bodies: dict[str, list[ET.Element]] = {}

        def walk(el: ET.Element, name: str) -> None:
            for g in el.findall("geom"):
                if (g.get("contype", "1"), g.get("conaffinity", "1")) != ("0", "0"):
                    bodies.setdefault(name, []).append(g)
            for b in el.findall("body"):
                walk(b, b.get("name"))

        walk(self.worldbody, "world")
        unknown = {b for pair in excludes for b in pair} - set(bodies)
        if unknown:
            raise ValueError(f"excluded bodies without collision geoms: {sorted(unknown)}")
        names = sorted(bodies)
        if len(names) > 30:
            raise ValueError(f"{len(names)} colliding bodies: too many for contype bits")
        bit = {n: 1 << (k + 1) for k, n in enumerate(names)}
        for n in names:
            aff = 1
            for m in names:
                if m == n or frozenset((n, m)) not in excludes:
                    aff |= bit[m]
            for g in bodies[n]:
                g.set("contype", str(bit[n]))
                g.set("conaffinity", str(aff))

    def _explicit_armature(self) -> None:
        """Write Genesis's implicit joint armature into the file: ``gs.morphs.MJCF`` gives every hinge or slide joint
        without an ``armature`` attribute ``default_armature`` = 0.1 (kg m^2 or kg; free joints are exempt), which is
        what every mechanism here was validated with unless it sets its own.  Explicit, the file states the physics it
        was checked with, whatever ``default_armature`` a loader passes."""
        for j in self.worldbody.iter("joint"):
            if j.get("type", "hinge") in ("hinge", "slide") and "armature" not in j.attrib:
                j.set("armature", GENESIS_DEFAULT_ARMATURE)

    def write(self, path: Path) -> Path:
        self._encode_excludes()
        self._explicit_armature()
        # the contact/equality sections must follow worldbody
        for sec in (self._contact, self._equality):
            if sec is not None:
                self.root.remove(sec)
                self.root.append(sec)
        ET.indent(self.root, space="  ")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(ET.tostring(self.root, encoding="unicode") + "\n")
        return path


def body(parent: ET.Element, name: str, pos=(0, 0, 0), quat=None) -> ET.Element:
    attrs = {"name": name}
    if np.any(np.abs(pos) > 0):
        attrs["pos"] = fmt(pos)
    if quat is not None:
        attrs["quat"] = fmt(quat)
    return ET.SubElement(parent, "body", **attrs)


def inertial(el: ET.Element, meshes: list[trimesh.Trimesh], mass: float, min_inertia: float = 1e-9) -> dict:
    """Inertial of ``meshes`` (body frame) at total ``mass``: their solid inertia (uniform density) scaled to it."""
    vols = [abs(m.volume) for m in meshes]
    if not all(m.is_volume for m in meshes):
        meshes = [m if m.is_volume else m.convex_hull for m in meshes]
        vols = [abs(m.volume) for m in meshes]
    rho = mass / sum(vols)
    com = sum(m.center_mass * v for m, v in zip(meshes, vols, strict=True)) / sum(vols)
    inertia = np.zeros((3, 3))
    for m, v in zip(meshes, vols, strict=True):
        mm = rho * v
        d = m.center_mass - com
        inertia += m.moment_inertia * (mm / m.mass) + mm * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    inertia = 0.5 * (inertia + inertia.T)
    w = np.linalg.eigvalsh(inertia)
    if w.min() < min_inertia:
        inertia += (min_inertia - w.min()) * np.eye(3)
    ET.SubElement(el, "inertial", pos=fmt(com), mass=f"{mass:.7g}",
                  fullinertia=fmt([inertia[0, 0], inertia[1, 1], inertia[2, 2],
                                   inertia[0, 1], inertia[0, 2], inertia[1, 2]]))
    return {"mass": mass, "com": com.tolist(), "inertia_diag": np.diag(inertia).tolist()}


def visual_geom(el: ET.Element, name: str, mesh: str, rgb, pos=None, quat=None) -> ET.Element:
    attrs = dict(name=name, type="mesh", mesh=mesh, contype="0", conaffinity="0", group=VISUAL_GROUP,
                 rgba=rgba(rgb))
    if pos is not None:
        attrs["pos"] = fmt(pos)
    if quat is not None:
        attrs["quat"] = fmt(quat)
    return ET.SubElement(el, "geom", **attrs)


def collision_geom(el: ET.Element, name: str, mu: float, *, mesh: str | None = None, box=None, cylinder=None,
                   sphere=None, pos=None, quat=None, rgb=(0.8, 0.2, 0.2), **extra) -> ET.Element:
    attrs = dict(name=name, group=COLLISION_GROUP, friction=f"{mu:.4g} 0.005 0.0001", solimp=SOLIMP,
                 rgba=rgba(rgb, 0.0))
    if mesh is not None:
        attrs.update(type="mesh", mesh=mesh)
    elif box is not None:
        attrs.update(type="box", size=fmt(np.asarray(box) * 0.5))
    elif cylinder is not None:      # (radius, length)
        attrs.update(type="cylinder", size=fmt([cylinder[0], 0.5 * cylinder[1]]))
    elif sphere is not None:
        attrs.update(type="sphere", size=fmt([sphere]))
    if pos is not None:
        attrs["pos"] = fmt(pos)
    if quat is not None:
        attrs["quat"] = fmt(quat)
    attrs.update({k: str(v) for k, v in extra.items()})
    return ET.SubElement(el, "geom", **attrs)


def export_mesh(mesh: trimesh.Trimesh, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)
    return path.name


def decimate(mesh: trimesh.Trimesh, max_faces: int) -> trimesh.Trimesh:
    """Quadric decimation down to ``max_faces`` for drawing (the collision geometry is built from the full mesh)."""
    if len(mesh.faces) <= max_faces:
        return mesh
    import fast_simplification

    v, f = fast_simplification.simplify(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64),
                                        target_reduction=1.0 - max_faces / len(mesh.faces))
    out = trimesh.Trimesh(v, f, process=True)
    return out if len(out.faces) > 0 else mesh


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    return trimesh.transformations.quaternion_from_matrix(T)          # w, x, y, z (MuJoCo's order)
