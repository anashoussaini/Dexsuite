"""Build the ContactBench 1.0 kit as DexSuite MJCF assets.

    CONTACTBENCH_ROOT=/path/to/contactbench-sim python -m scripts.assets.contactbench.build [--assets KEY ...]

reads the kit of a contactbench-sim checkout (``assets/kit``: STL parts, ``catalog.json``, ``sim.yaml``) and writes
``dexsuite/models/objects/contactbench/``:

    <asset_slug>/<variant>.xml          one MJCF per variant (``<variant>.<role>.xml`` for the roles of an assembly)
    <asset_slug>/meshes/visual/*.stl    the printed parts, decimated for drawing, CAD frame, metres
    <asset_slug>/meshes/collision/...   CoACD pieces (OBJ) of the parts that collide as meshes
    <static_slug>/<variant>.installed*.xml   threaded pairs installed on their static part
                                        (``mechanisms/thread.py``; rebuilt with the static part)
    manifest.json                       every variant: files, bodies, joints, parameters and their provenance
    IMPORT_REPORT.txt, ATTRIBUTION.txt

Charging block 5 is on the website but not in the sim kit: ``kit.py`` adds it from ``kit_extra/`` (its manifest entry
has a ``source``).  Variant names are explained in ``naming.py`` and ``docs/contactbench.md``.  ``--assets`` limits the build to some
assets (the manifest keeps the entries of the others).  Decompositions are cached (``collision.CACHE``).
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.assets.contactbench import collision, kit as kitmod, naming, rigid  # noqa: E402
from scripts.assets.contactbench.mechanisms import MECHANISMS  # noqa: E402

OUT = REPO / "dexsuite" / "models" / "objects" / "contactbench"
MANIFEST_VERSION = 1


def all_choices(asset: kitmod.Asset) -> list[dict[str, str | None]]:
    """Every variant of ``asset``: the cross product of its variation axes (groups sharing a slot form one axis:
    exactly one of them is chosen), or its combinations."""
    if asset.combinations:
        return asset.variant_choices()
    if not asset.groups:
        return [{}]
    axes: list[list[dict[str, str | None]]] = []
    slots: dict[str, list[kitmod.Group]] = {}
    for g in asset.groups:
        if g.slot:
            slots.setdefault(g.slot, []).append(g)
        else:
            axes.append([{g.variation: v.label} for v in g.variants])
    for groups in slots.values():
        axis = []
        for g in groups:
            for v in g.variants:
                axis.append({gg.variation: (v.label if gg is g else None) for gg in groups})
        axes.append(axis)
    out = []
    for combo in itertools.product(*axes):
        c: dict[str, str | None] = {}
        for d in combo:
            c.update(d)
        out.append(c)
    return out


def _decompose_job(args):
    key, part_file, settings = args
    kit = kitmod.load_kit()
    part = next(p for a in [kit[key]] for p in _all_parts(a) if str(p.file) == part_file)
    t = time.time()
    collision.decompose(part.mesh(), part.sha256, settings)
    return part.name, round(time.time() - t, 1)


def _all_parts(asset: kitmod.Asset) -> list[kitmod.Part]:
    seen, out = set(), []
    for p in list(asset.base) + [p for g in asset.groups for v in g.variants for p in v.parts] + [
            p for _, ps in asset.combinations for p in ps]:
        if str(p.file) not in seen:
            seen.add(str(p.file))
            out.append(p)
    return out


def predecompose(kit: kitmod.Kit, keys: list[str], jobs: int) -> None:
    work = []
    for key in keys:
        a = kit[key]
        if a.kind == "mechanism":
            mech = MECHANISMS[a.sim["model"]]
            for p in _all_parts(a):
                s = mech.decomp(a, p)
                if s is not None:
                    work.append((key, str(p.file), s))
        else:
            for p in _all_parts(a):
                work.append((key, str(p.file), rigid.decomp_for(a)))
    todo = [w for w in work if not (collision.CACHE / f"{w[2].key(_sha(kit, w))}.npz").exists()]
    print(f"decompose: {len(work)} parts, {len(todo)} not cached", flush=True)
    if todo:
        with ProcessPoolExecutor(max(1, min(jobs, len(todo)))) as ex:
            for name, dt in ex.map(_decompose_job, todo):
                print(f"  {name}: {dt}s", flush=True)


def _sha(kit, w):
    key, file, _ = w
    return next(p.sha256 for p in _all_parts(kit[key]) if str(p.file) == file)


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_asset(kit: kitmod.Kit, key: str) -> tuple[dict, dict]:
    asset = kit[key]
    slug = naming.asset_slug(key)
    model_dir = OUT / slug
    model_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    cache = rigid.PartCache(model_dir, report)
    variants = {}
    for choice in all_choices(asset):
        vslug = naming.variant_slug(asset.groups, choice)
        if asset.kind == "mechanism":
            entry = MECHANISMS[asset.sim["model"]].build(kit, asset, choice, vslug, model_dir, cache)
        else:
            entry = rigid.build_variant(kit, asset, choice, vslug, model_dir, cache)
        entry["choice"] = {k: v for k, v in choice.items() if v is not None}
        variants[vslug] = entry
    default = naming.variant_slug(asset.groups, {g: (v.label if v else None) for g, v in asset.resolve().items()})
    entry = {
        "key": key,
        "name": asset.name,
        "note": asset.note,
        "kind": asset.kind,
        "sim": {k: v for k, v in asset.sim.items() if k != "parts"},
        "axes": [{"variation": g.variation, "letter": naming.axis_letter(g.variation), "slot": g.slot,
                  "values": {v.label: naming.token(g.variation, v.label) for v in g.variants},
                  "default": g.default().label} for g in asset.groups],
        "default_variant": default,
        "variants": variants,
    }
    if asset.source:                        # not from the sim kit (kit.EXTRA)
        entry["source"] = asset.source
    return entry, report


def write_report(manifest: dict, reports: dict[str, dict]) -> None:
    lines = [f"# ContactBench kit -> DexSuite MJCF (scripts/assets/contactbench/build.py)",
             f"# source: contactbench-sim {manifest['source']['commit']} ({manifest['source']['url']})", ""]
    for key, a in manifest["assets"].items():
        lines.append(f"{naming.asset_slug(key)}  [{a['kind']}]  {a['name']}: {len(a['variants'])} variant(s)")
        for part, r in sorted(reports.get(key, {}).items()):
            if r.get("mode") == "coacd":
                lines.append(f"  {part}: {r['pieces']} CoACD piece(s), threshold {r['threshold']}, surface covered "
                             f"{r['surface_covered']:.3f}, volume x{r['volume_ratio']:.2f}, bulge {r['max_bulge_mm']} mm")
            else:
                lines.append(f"  {part}: {r}")
        lines.append("")
    (OUT / "IMPORT_REPORT.txt").write_text("\n".join(lines))
    extra = [a for a in manifest["assets"].values() if a.get("source")]
    (OUT / "ATTRIBUTION.txt").write_text(
        "Source: ContactBench 1.0 printable kit (Xiang, Wang, Bohg, Yuan; arXiv:2610.24512;\n"
        "https://jingyi-xiang.github.io/contactbench/), as transcribed in contactbench-sim/assets/kit\n"
        f"(https://github.com/Michaelwyx/contactbench-sim, commit {manifest['source']['commit']}).\n"
        "Licence: MIT, Copyright (c) 2026 Yixuan Wang (contactbench-sim LICENSE).\n"
        + "".join(f"{a['name']}: not in the sim kit; from the ContactBench website\n"
                  + "".join(f"({f['url']}),\n" for f in a["source"]["files"])
                  + "vendored in scripts/assets/contactbench/kit_extra/ (the website states no licence).\n"
                  for a in extra)
        + "Generated by scripts/assets/contactbench/build.py: parts decimated for drawing, collision decomposed\n"
        "(CoACD) or rebuilt from primitives, mechanisms re-modelled for Genesis with ContactBench's parameters.\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="*", help="kit keys (default: all)")
    ap.add_argument("--jobs", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--verify", action="store_true", help="check every part file against its catalog SHA-256")
    a = ap.parse_args(argv)
    kit = kitmod.load_kit()
    keys = a.assets or list(kit)
    for k in keys:
        if k not in kit:
            raise SystemExit(f"unknown asset {k!r}; one of {sorted(kit)}")
        if kit[k].kind == "mechanism" and kit[k].sim["model"] not in MECHANISMS:
            raise SystemExit(f"{k}: mechanism model {kit[k].sim['model']!r} has no builder yet")
    if a.verify:
        bad = [p.file for k in keys for p in _all_parts(kit[k]) if not p.verify()]
        if bad:
            raise SystemExit(f"{len(bad)} part file(s) differ from the catalog: {bad[:5]}")
    predecompose(kit, keys, a.jobs)
    OUT.mkdir(parents=True, exist_ok=True)
    built = {}
    reports_new = {}
    for k in keys:
        t = time.time()
        built[k], reports_new[k] = build_asset(kit, k)
        print(f"{k}: {len(built[k]['variants'])} variant(s) in {time.time() - t:.1f}s", flush=True)
    _build_installed(kit, built, a.jobs)
    # several builds may run at once (one per asset family): merge into the manifest under a lock
    import fcntl

    with open(OUT / ".manifest.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _merge(kit, built, reports_new)


#: variant-entry tables written by other builders (``mechanisms/thread.py``: the installed threaded pairs)
CARRIED_OVER = ("installed",)


def _build_installed(kit, built: dict, jobs: int) -> None:
    """The installed threaded pairs (``mechanisms/thread.py``) of every static part in ``built``, into its entries."""
    from scripts.assets.contactbench.mechanisms import thread

    todo = [(kind, c) for kind, c in thread.G.pairs() if thread.static_key(kind, c)[0] in built]
    if not todo:
        return
    t = time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(todo)))) as ex:
        for skey, svar, key, entry in ex.map(thread._job, todo):
            built[skey]["variants"][svar].setdefault("installed", {})[key] = entry
    for k in {thread.static_key(kind, c)[0] for kind, c in todo}:
        for v in built[k]["variants"].values():
            if "installed" in v:
                v["installed"] = dict(sorted(v["installed"].items()))
    print(f"threaded pairs: {len(todo)} installed file(s) in {time.time() - t:.1f}s", flush=True)


def _merge(kit, built: dict, reports_new: dict) -> None:
    mpath = OUT / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"assets": {}}
    commit = git_commit(kit.root)
    manifest.update(version=MANIFEST_VERSION, source={
        "url": "https://github.com/Michaelwyx/contactbench-sim", "commit": commit,
        "pinned": kitmod.PINNED_COMMIT, "catalog_version": kit.catalog.get("version")})
    rpath = OUT / ".import_report.json"
    reports = json.loads(rpath.read_text()) if rpath.exists() else {}
    # tables that other builders add to a variant entry survive a rebuild that does not remake them
    for k, a in built.items():
        old_vs = manifest["assets"].get(k, {}).get("variants", {})
        for vs, v in a["variants"].items():
            for extra in CARRIED_OVER:
                if extra not in v and extra in old_vs.get(vs, {}):
                    v[extra] = old_vs[vs][extra]
    manifest["assets"].update(built)
    reports.update(reports_new)
    manifest["assets"] = dict(sorted(manifest["assets"].items()))
    mpath.write_text(json.dumps(manifest, indent=1) + "\n")
    rpath.write_text(json.dumps(reports, indent=1) + "\n")
    write_report(manifest, reports)


if __name__ == "__main__":
    main()
