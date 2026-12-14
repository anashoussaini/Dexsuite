"""Mechanism builders of the ContactBench kit (``kind: mechanism`` in sim.yaml), by sim.yaml ``model`` name.

A builder module ``mechanisms/<model>.py`` provides

    decomp(asset, part) -> collision.Decomp | None     CoACD settings for a part that collides as a mesh
    build(kit, asset, choice, slug, model_dir, cache) -> dict
                                                       writes the variant's MJCF, returns its manifest entry

and keeps ContactBench's parameter values with their provenance (measured / fitted / estimated / conditioning).
Modules are found by name, so adding ``mechanisms/<model>.py`` registers it.
"""

from __future__ import annotations

import importlib


class _Registry(dict):
    def __missing__(self, model: str):
        try:
            mod = importlib.import_module(f"{__name__}.{model}")
        except ModuleNotFoundError as e:
            if e.name == f"{__name__}.{model}":
                raise KeyError(model) from None
            raise
        self[model] = mod
        return mod

    def __contains__(self, model) -> bool:
        try:
            self[model]
        except KeyError:
            return False
        return True


MECHANISMS: dict = _Registry()
