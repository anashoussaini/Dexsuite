"""Free objects, fixtures and assemblies of the ContactBench kit (``kind: free | fixture | assembly`` in sim.yaml).

* free       one dynamic body (``<freejoint/>``) welding all the variant's parts, mass from the print profile;
* fixture    the same body without a joint: Genesis fixes an MJCF root body without joints to the world;
* assembly   one file per part ROLE (``roles`` in sim.yaml: the bottle is a fixture, its cap is free), written as
             ``<variant>.<role>.xml``; ContactBench lets the thread act through SDF contact, which Genesis 0.4.3
             cannot do, so the files carry the parts as rigid bodies and the thread is a joint model added by the
             task (``docs/contactbench.md``, "Threads").
"""

from __future__ import annotations

import numpy as np
import trimesh

from . import collision, mjcf
from .kit import Asset, Kit, Part
from .parts import custom_collision

#: CoACD settings by asset key (the default suits compact parts; thin walls, slots and pegs need finer ones)
DECOMP = {
    "cup": collision.Decomp(threshold=0.01, max_hulls=96),
    "card-holder": collision.Decomp(threshold=0.01, max_hulls=64),
    "hanging-board": collision.Decomp(threshold=0.01, max_hulls=64),
    "utensil-bin-horizontal": collision.Decomp(threshold=0.015, max_hulls=64),
    "utensil-bin-vertical": collision.Decomp(threshold=0.015, max_hulls=64),
    "fastener-bin": collision.Decomp(threshold=0.015, max_hulls=64),
    "toy-assembly-block": collision.Decomp(threshold=0.015, max_hulls=64),
    "lightbulb-slot": collision.Decomp(threshold=0.015, max_hulls=64),
    "keyring": collision.Decomp(threshold=0.015, max_hulls=48),
}
DEFAULT_DECOMP = collision.Decomp(threshold=0.02, max_hulls=32)
VISUAL_MAX_FACES = 8000


def decomp_for(asset: Asset) -> collision.Decomp:
    return DECOMP.get(asset.key, DEFAULT_DECOMP)


def role_of(asset: Asset, part: Part) -> str:
    """Role of a part of an assembly: the part-name pattern's stem (``cap_*`` -> ``cap``) and its kind."""
    for pat, kind in (asset.sim.get("roles") or {}).items():
        if pat == part.name or (pat.endswith("*") and part.name.startswith(pat[:-1])):
            return pat.rstrip("*").rstrip("_"), kind
    return "part", "free"


class PartCache:
    """Writes each part's drawing and collision pieces once per asset directory; returns MJCF mesh names."""

    def __init__(self, model_dir, report: dict):
        self.dir = model_dir
        self.report = report

    def visual(self, model: mjcf.Model, part: Part) -> str:
        file = f"visual/{part.name}.stl"
        path = self.dir / "meshes" / file
        if not path.exists():
            mjcf.export_mesh(mjcf.decimate(part.mesh(), VISUAL_MAX_FACES), path)
        return model.mesh(f"v_{part.name}", file)

    def pieces(self, model: mjcf.Model, part: Part, settings: collision.Decomp) -> list[str]:
        pcs = collision.decompose(part.mesh(), part.sha256, settings)
        names = []
        for i, p in enumerate(pcs):
            file = f"collision/{part.name}/{i:02d}.obj"
            path = self.dir / "meshes" / file
            if not path.exists():
                mjcf.export_mesh(p, path)
            names.append(model.mesh(f"c_{part.name}_{i:02d}", file))
        if part.name not in self.report:
            self.report[part.name] = {"mode": "coacd", "threshold": settings.threshold, "max_hulls": settings.max_hulls,
                                      **collision.cached_coverage(part, pcs, settings)}
        return names


def add_shapes(model: mjcf.Model, b, part: Part, shapes: list[dict], mu: float, origin: np.ndarray,
               cache: PartCache) -> None:
    """Custom collision shapes of ``part`` (CAD frame, see parts/__init__.py) on body ``b`` (frame at ``origin``)."""
    for i, sh in enumerate(shapes):
        name = sh.get("name", f"{part.name}_p{i:02d}")
        friction = float(sh.get("mu", mu))
        pos = np.asarray(sh.get("pos", (0.0, 0.0, 0.0)), float) - origin
        quat = sh.get("quat")
        if "mesh" in sh:
            file = f"collision/{part.name}_custom/{i:02d}.obj"
            path = cache.dir / "meshes" / file
            mjcf.export_mesh(sh["mesh"].convex_hull, path)
            mjcf.collision_geom(b, name, friction, mesh=model.mesh(f"c_{part.name}_custom_{i:02d}", file),
                                pos=-origin)
        elif "box" in sh:
            mjcf.collision_geom(b, name, friction, box=sh["box"], pos=pos, quat=quat)
        elif "cylinder" in sh:
            mjcf.collision_geom(b, name, friction, cylinder=sh["cylinder"], pos=pos, quat=quat)
        elif "sphere" in sh:
            mjcf.collision_geom(b, name, friction, sphere=sh["sphere"], pos=pos)
        else:
            raise ValueError(f"{part.name}: unknown custom shape {sorted(sh)}")
    cache.report.setdefault(part.name, {"mode": "custom", "shapes": len(shapes)})


def rigid_body(model: mjcf.Model, kit: Kit, asset: Asset, parts: list[Part], name: str, *, free: bool,
               cache: PartCache, extra_boxes: list[dict] | None = None, mu: float | None = None) -> dict:
    """One rigid body welding ``parts`` (CAD frame) under ``model.worldbody``; returns its manifest entry."""
    tms = [p.mesh() for p in parts]
    boxes = []
    for ex in extra_boxes or []:
        size = np.asarray(ex["size_mm"], float) * 1e-3
        c = np.asarray(ex["center_mm"], float) * 1e-3
        boxes.append((ex, size, c, trimesh.creation.box(size, trimesh.transformations.translation_matrix(c))))
    lo = np.min([m.bounds[0] for m in tms] + [b[3].bounds[0] for b in boxes], axis=0)
    hi = np.max([m.bounds[1] for m in tms] + [b[3].bounds[1] for b in boxes], axis=0)
    origin = 0.5 * (lo + hi)
    b = mjcf.body(model.worldbody, name)
    if free:
        import xml.etree.ElementTree as ET

        ET.SubElement(b, "freejoint", name=f"{name}_free")
    masses = [kit.part_mass(asset, p) for p in parts] + [float(ex.get("mass_g", 0.0)) * 1e-3 for ex, *_ in boxes]
    shifted = [m.copy().apply_translation(-origin) for m in tms] + [bx[3].copy().apply_translation(-origin)
                                                                   for bx in boxes]
    inertia = mjcf.inertial(b, shifted, float(sum(masses)))
    settings = decomp_for(asset)
    for p in parts:
        mjcf.visual_geom(b, f"{p.name}_visual", cache.visual(model, p), p.rgb, pos=-origin)
        friction = mu if mu is not None else float(asset.setting(p.name, "mu", kit.sim_defaults, 0.5))
        shapes = custom_collision(asset.key, p)
        if shapes is not None:
            add_shapes(model, b, p, shapes, friction, origin, cache)
            continue
        for i, mesh_name in enumerate(cache.pieces(model, p, settings)):
            mjcf.collision_geom(b, f"{p.name}_c{i:02d}", friction, mesh=mesh_name, pos=-origin)
    for ex, size, c, _ in boxes:
        rgb = tuple(float(x) / 255.0 for x in ex.get("color", (200, 200, 200)))
        import xml.etree.ElementTree as ET

        ET.SubElement(b, "geom", name=f"{ex['name']}_visual", type="box", size=mjcf.fmt(size * 0.5),
                      pos=mjcf.fmt(c - origin), contype="0", conaffinity="0", group=mjcf.VISUAL_GROUP,
                      rgba=mjcf.rgba(rgb))
        mjcf.collision_geom(b, f"{ex['name']}_c", float(ex.get("mu", 0.5)), box=size, pos=c - origin)
    return {"body": name, "fixed": not free, "mass": float(sum(masses)), "origin_cad": origin.tolist(),
            "bounds": [(lo - origin).tolist(), (hi - origin).tolist()], "parts": [p.name for p in parts],
            "inertia_diag": inertia["inertia_diag"]}


def build_variant(kit: Kit, asset: Asset, choice: dict, slug: str, model_dir, cache: PartCache) -> dict:
    """Write the MJCF file(s) of one variant of a free / fixture / assembly asset; returns its manifest entry."""
    from .naming import asset_slug

    parts = asset.parts(choice)
    stem = slug or asset_slug(asset.key)
    out = {"files": {}, "bodies": {}}
    if asset.kind == "assembly":
        roles: dict[str, tuple[str, list[Part]]] = {}
        for p in parts:
            role, kind = role_of(asset, p)
            roles.setdefault(role, (kind, []))[1].append(p)
        for role, (kind, ps) in roles.items():
            model = mjcf.Model(f"contactbench_{asset_slug(asset.key)}_{stem}_{role}")
            out["bodies"][role] = rigid_body(model, kit, asset, ps, role, free=(kind == "free"), cache=cache)
            out["files"][role] = model.write(model_dir / f"{stem}.{role}.xml").name
        return out
    model = mjcf.Model(f"contactbench_{asset_slug(asset.key)}_{stem}")
    role = asset_slug(asset.key)
    out["bodies"][role] = rigid_body(model, kit, asset, parts, role, free=(asset.kind == "free"), cache=cache,
                                     extra_boxes=asset.sim.get("extra_boxes"))
    out["files"][role] = model.write(model_dir / f"{stem}.xml").name
    return out
