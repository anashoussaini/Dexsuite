"""Custom collision geometry for parts of free / fixture / assembly assets, by asset slug.

By default ``rigid.py`` collides every part as CoACD convex pieces.  A module ``parts/<asset_slug>.py`` replaces that
for the parts it knows with

    collision(part) -> list[dict] | None

returning, in the part's CAD frame (metres), a list of shapes, each one of
    {"box": (sx, sy, sz), "pos": (x, y, z), "quat": (w, x, y, z)}           full sizes
    {"cylinder": (radius, length), "pos": ..., "quat": ...}                 axis along local z
    {"sphere": radius, "pos": ...}
    {"mesh": trimesh.Trimesh}                                               a convex piece (hull taken)
optionally with "mu" and "name"; ``None`` keeps CoACD for that part.  Clearance-critical features (a charger's
blades, a USB plug) are built this way from measurements of the CAD.
"""

from __future__ import annotations

import importlib


def custom_collision(asset_key: str, part):
    slug = asset_key.replace("-", "_")
    try:
        mod = importlib.import_module(f"{__name__}.{slug}")
    except ModuleNotFoundError as e:
        if e.name == f"{__name__}.{slug}":
            return None
        raise
    return mod.collision(part)
