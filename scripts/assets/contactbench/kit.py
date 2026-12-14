"""Read the ContactBench 1.0 printable kit (``assets/kit`` of a contactbench-sim checkout).

The kit is the asset page of https://jingyi-xiang.github.io/contactbench/assets.html transcribed by ContactBench's own
importer: ``catalog.json`` (every asset, its parts, its variant groups, its print colours and a SHA-256 per file),
``sim.yaml`` (how each asset is simulated: kind, friction, masses, mechanism model) and the STL files (millimetres,
Z up, every part of an asset in place in the asset's CAD assembly frame).

This module mirrors ``force_bench.kit.catalog`` (MIT, Copyright (c) 2026 Yixuan Wang) without its Newton dependency,
so the DexSuite importer can resolve variants exactly as ContactBench does: a variant is chosen by its label, by a
unique part of a label, or as ``{variation: label}``; groups that share a ``slot`` are alternatives (a handle or a
knob on the doorknob module); assets defined by ``combinations`` (a light bulb's size x its number of turns) take
one label from each group.

One asset of the website is not in the contactbench-sim kit: charging block 5.  Its STL is vendored in
``kit_extra/`` (:data:`EXTRA`, with its URL and SHA-256) and added to every loaded kit with the sim.yaml settings of
charging blocks 1-4.  The website's files share the kit's frame and units (its ``charging_block_1.stl`` is
byte-identical to the kit's).

Set ``CONTACTBENCH_ROOT`` to the contactbench-sim checkout (default: ``../contactbench-sim`` next to this repo).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
import yaml

MM = 1e-3
REPO = Path(__file__).resolve().parents[3]
CONTACTBENCH_ROOT = Path(os.environ.get("CONTACTBENCH_ROOT", REPO.parent / "contactbench-sim"))
#: the contactbench-sim commit the importer was written and checked against
PINNED_COMMIT = "f51f6aab24ac72c8b4435643efe058c07d73c735"


#: assets of the website that the contactbench-sim kit does not carry: STL files vendored in ``kit_extra/``, each
#: simulated with the sim.yaml settings of ``sim_as`` (sim.yaml has no entry for it)
SITE = "https://jingyi-xiang.github.io/contactbench/"
EXTRA_DIR = Path(__file__).resolve().parent / "kit_extra"
EXTRA = {
    "charging-block-5": {
        "name": "Charging block 5", "note": "", "site": "assets.html#charging-block-5", "sim_as": "charging-block-1",
        "parts": [{"name": "charging_block_5", "file": "charging_block_5.stl", "color_name": "white",
                   "sha256": "903c11c960f7e43321a47b7868bf1b6af2264cbba5bf8cf060d1d29e7bf3e45e",
                   "url": SITE + "website_assets/benchmark_assets/for_printing/charging_blocks/charging_block_5.stl"}],
    },
}


class KitNotFound(FileNotFoundError):
    """There is no contactbench-sim checkout where the kit is looked for (``CONTACTBENCH_ROOT``)."""


def kit_dir(root: Path | None = None) -> Path:
    return Path(root or CONTACTBENCH_ROOT) / "assets" / "kit"


@dataclass(frozen=True)
class Part:
    """One printable part file."""

    name: str
    file: Path
    rgb: tuple[float, float, float]  # 0..1
    color_name: str
    sha256: str

    def mesh(self) -> trimesh.Trimesh:
        """The part in METRES, in its asset's CAD assembly frame (a copy: safe to transform)."""
        return _load_mesh(str(self.file)).copy()

    def verify(self) -> bool:
        return hashlib.sha256(self.file.read_bytes()).hexdigest() == self.sha256


@functools.lru_cache(maxsize=None)
def _load_mesh(path: str) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh", process=True)
    m.apply_scale(MM)
    return m


@dataclass
class Variant:
    label: str
    parts: list[Part]
    default: bool = False


@dataclass
class Group:
    variation: str
    variants: list[Variant]
    slot: str | None = None

    def labels(self) -> list[str]:
        return [v.label for v in self.variants]

    def default(self) -> Variant:
        return next((v for v in self.variants if v.default), self.variants[0])

    def find(self, label: str) -> Variant | None:
        exact = [v for v in self.variants if v.label == label]
        if exact:
            return exact[0]
        loose = [v for v in self.variants if label.lower() in v.label.lower()]
        return loose[0] if len(loose) == 1 else None


@dataclass
class Asset:
    key: str
    name: str
    note: str
    base: list[Part]
    groups: list[Group]
    combinations: list[tuple[tuple[str, ...], list[Part]]]
    sim: dict = field(default_factory=dict)
    source: dict | None = None      # an asset from outside the kit (:data:`EXTRA`): where it comes from

    @property
    def kind(self) -> str:
        return self.sim.get("kind", "free")

    def resolve(self, choice: dict[str, str | None] | str | None = None) -> dict[str, Variant | None]:
        """{group variation: chosen Variant (None for an unused alternative in a shared slot)}."""
        if isinstance(choice, str):
            choice = {"": choice}
        choice = dict(choice or {})
        picked: dict[str, Variant | None] = {}
        for key, label in list(choice.items()):
            if label is None:
                if not any(g.variation == key for g in self.groups):
                    raise KeyError(f"{self.key}: no variation {key!r} in {[g.variation for g in self.groups]}")
                picked[key] = None
                continue
            groups = [g for g in self.groups if g.variation == key] if key else [g for g in self.groups if g.find(label)]
            if len(groups) != 1:
                raise KeyError(f"{self.key}: cannot place {label!r} in one group of {[g.variation for g in self.groups]}")
            v = groups[0].find(label)
            if v is None:
                raise KeyError(f"{self.key}: no variant {label!r} in {groups[0].variation!r}; one of {groups[0].labels()}")
            picked[groups[0].variation] = v
        slots_taken = {g.slot for g in self.groups if picked.get(g.variation) is not None and g.slot}
        for g in self.groups:
            if g.variation in picked:
                continue
            if g.slot and g.slot in slots_taken:
                picked[g.variation] = None
                continue
            picked[g.variation] = g.default()
            if g.slot:
                slots_taken.add(g.slot)
        return picked

    def parts(self, choice: dict[str, str | None] | str | None = None) -> list[Part]:
        """Base parts plus the parts of the chosen variants (defaults where not given)."""
        picked = self.resolve(choice)
        out = list(self.base)
        if self.combinations:
            labels = tuple(picked[g.variation].label for g in self.groups)
            for combo, parts in self.combinations:
                if tuple(combo) == labels:
                    return out + parts
            raise KeyError(f"{self.key}: no combination {labels}")
        for g in self.groups:
            v = picked[g.variation]
            if v is not None:
                out += v.parts
        return out

    def variant_choices(self) -> list[dict[str, str]]:
        """ContactBench's checked set: each variant of each group once, the others at their defaults (every
        combination for an asset defined by combinations)."""
        if self.combinations:
            return [dict(zip([g.variation for g in self.groups], combo, strict=True)) for combo, _ in self.combinations]
        if not self.groups:
            return [{}]
        out = []
        for g in self.groups:
            for v in g.variants:
                out.append({g.variation: v.label})
        return out

    def part(self, name: str, choice=None) -> Part:
        for p in self.parts(choice):
            if p.name == name:
                return p
        raise KeyError(f"{self.key}: no part {name!r}")

    def setting(self, part: str | None, key: str, defaults: dict, default=None):
        """sim.yaml lookup: asset.parts.<part>.<key>, then asset.<key>, then defaults.<key>."""
        if part:
            for pattern, over in (self.sim.get("parts") or {}).items():
                if (pattern == part or (pattern.endswith("*") and part.startswith(pattern[:-1]))) and key in over:
                    return over[key]
        if key in self.sim:
            return self.sim[key]
        return defaults.get(key, default)


class Kit(dict):
    """{asset key: Asset}, plus the defaults of sim.yaml and the raw catalog."""

    def __init__(self, assets: dict[str, Asset], sim_defaults: dict, catalog: dict, root: Path):
        super().__init__(assets)
        self.sim_defaults = sim_defaults
        self.catalog = catalog
        self.root = root

    def part_mass(self, asset: Asset, part: Part) -> float:
        grams = asset.setting(part.name, "mass_g", self.sim_defaults)
        if grams is not None:
            return float(grams) * 1e-3
        pr = self.sim_defaults.get("print", {})
        return print_mass(part.mesh(), density=float(pr.get("density", 1240.0)), infill=float(pr.get("infill", 0.20)),
                          wall=float(pr.get("wall_mm", 0.8)) * MM)


def _rgb(c, colors) -> tuple[float, float, float]:
    if isinstance(c, str):
        c = colors.get(c)
    if not c:
        c = [200, 200, 200]
    return tuple(float(x) / 255.0 for x in c[:3])


@functools.lru_cache(maxsize=None)
def load_kit(root: str | None = None) -> Kit:
    kdir = kit_dir(Path(root) if root else None)
    cat_path = kdir / "catalog.json"
    if not cat_path.exists():
        raise KitNotFound(f"{cat_path} not found: set CONTACTBENCH_ROOT to a contactbench-sim checkout")
    cat = json.loads(cat_path.read_text())
    sim = yaml.safe_load((kdir / "sim.yaml").read_text())
    defaults = sim.get("defaults", {})
    colors = cat["colors"]

    def parts_of(lst):
        return [Part(p["name"], kdir / p["file"], _rgb(p.get("color_name") or p.get("color"), colors),
                     str(p.get("color_name") or ""), p["sha256"]) for p in lst or []]

    assets = {}
    for key, a in cat["assets"].items():
        groups = [Group(g["variation"], [Variant(v["label"], parts_of(v.get("parts")), v.get("default", False))
                                         for v in g["variants"]], g.get("slot"))
                  for g in a.get("groups", [])]
        combos = [(tuple(c["variants"]), parts_of(c["parts"])) for c in a.get("combinations", [])]
        assets[key] = Asset(key, a["name"], a.get("note", ""), parts_of(a.get("parts")), groups, combos,
                            (sim.get("assets") or {}).get(key, {}))
    for key, a in EXTRA.items():
        if key in assets:                   # a kit release that carries it: the kit's own entry wins
            continue
        parts = [Part(p["name"], EXTRA_DIR / p["file"], _rgb(p["color_name"], colors), p["color_name"], p["sha256"])
                 for p in a["parts"]]
        assets[key] = Asset(key, a["name"], a["note"], parts, [], [], dict((sim.get("assets") or {})[a["sim_as"]]),
                            source=extra_source(key))
    return Kit(assets, defaults, cat, kdir)


def extra_source(key: str) -> dict:
    """The provenance of an :data:`EXTRA` asset, for its manifest entry."""
    a = EXTRA[key]
    files = [{"part": p["name"], "url": p["url"], "sha256": p["sha256"],
              "file": f"scripts/assets/contactbench/kit_extra/{p['file']}"} for p in a["parts"]]
    return {"from": "ContactBench website, not in the contactbench-sim kit", "site": SITE + a["site"],
            "files": files,
            "frame": "the kit's CAD frame and units (mm, Z up; the website's charging_block_1.stl is byte-identical "
                     "to the kit's)",
            "sim": f"sim.yaml settings of {a['sim_as']} (sim.yaml has no entry for {key})",
            "mass, inertia": "estimated from the CAD: the printed volume with sim.yaml's print profile (PLA "
                             "1240 kg/m^3, 0.8 mm walls, 20 % infill), as for the kit's parts without mass_g"}


def print_mass(mesh: trimesh.Trimesh, *, density: float = 1240.0, infill: float = 0.20, wall: float = 0.0008) -> float:
    """Mass [kg] of an FDM print of ``mesh`` (metres): solid walls of thickness ``wall`` plus sparse infill.

    ContactBench's estimate for the asset page's print profile (PLA, 0.4 mm nozzle, two perimeters, 20 % infill):
    the wall volume is surface area x wall thickness, capped at the part volume, so thin parts come out solid."""
    volume = float(abs(mesh.volume))
    shell = min(volume, float(mesh.area) * wall)
    return density * (shell + infill * (volume - shell))


def bounds(meshes: list[trimesh.Trimesh]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    return lo, hi
