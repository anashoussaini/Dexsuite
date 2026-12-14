"""Collision geometry for the ContactBench kit in Genesis 0.4.3.

ContactBench collides the printed parts as signed-distance fields of the full meshes (Newton's SDF narrow phase).
Genesis 0.4.3 collides convex shapes: every collision mesh becomes its convex hull.  So each part is decomposed
offline with CoACD into convex pieces, the same ``"coacd"`` mode as ``scripts/assets/artiverse_import.py``, and the
pieces are written as OBJ files next to the MJCF.  What a decomposition cannot keep (slots and gaps narrower than
its concavity tolerance, threads) is modelled by the mechanism builders with primitives measured on the CAD, or by
joints; see ``docs/contactbench.md``.

Decompositions are cached on disk by the part's SHA-256 and the CoACD settings, so a rebuild only decomposes what
changed (``CONTACTBENCH_CACHE``, default ``~/.cache/dexsuite/contactbench``).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh

CACHE = Path(os.environ.get("CONTACTBENCH_CACHE", Path.home() / ".cache" / "dexsuite" / "contactbench"))


@dataclass(frozen=True)
class Decomp:
    """CoACD settings (``threshold`` is the concavity tolerance relative to the part's bounding-box diagonal)."""

    threshold: float = 0.04
    max_hulls: int = 32
    max_hull_vertices: int = 64
    resolution: int = 2000
    preprocess_resolution: int = 50
    seed: int = 0

    def key(self, sha256: str) -> str:
        blob = json.dumps({"sha": sha256, **asdict(self), "v": 1}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:20]


def decompose(mesh: trimesh.Trimesh, sha256: str, settings: Decomp = Decomp()) -> list[trimesh.Trimesh]:
    """Convex pieces of ``mesh`` (metres, any frame: the pieces are in the same frame)."""
    path = CACHE / f"{settings.key(sha256)}.npz"
    if path.exists():
        z = np.load(path)
        return [trimesh.Trimesh(z[f"v{i}"], z[f"f{i}"], process=False) for i in range(int(z["n"]))]
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(
        coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)),
        threshold=settings.threshold,
        max_convex_hull=settings.max_hulls,
        resolution=settings.resolution,
        preprocess_resolution=settings.preprocess_resolution,
        max_ch_vertex=settings.max_hull_vertices,
        seed=settings.seed,
    )
    pieces = []
    for v, f in parts:
        hull = trimesh.Trimesh(np.asarray(v), np.asarray(f), process=True).convex_hull
        if hull.volume > 1e-12:
            pieces.append(hull)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, n=len(pieces), **{f"v{i}": p.vertices for i, p in enumerate(pieces)},
                        **{f"f{i}": p.faces for i, p in enumerate(pieces)})
    tmp.replace(path)
    return pieces


def hull(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    return [mesh.convex_hull]


def coverage(mesh: trimesh.Trimesh, pieces: list[trimesh.Trimesh], n: int = 4000, seed: int = 0) -> dict:
    """How well the pieces cover the part: the fraction of points sampled on the part's surface that lie inside or
    within 0.25 mm of a piece, the pieces' total volume over the part's, and the largest distance from the part of
    a point sampled on the pieces' surfaces (how far the collision geometry bulges out, e.g. over a slot)."""
    rng = np.random.default_rng(seed)
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=int(rng.integers(1 << 31)))
    d = np.full(len(pts), np.inf)
    for p in pieces:
        d = np.minimum(d, -trimesh.proximity.signed_distance(p, pts))   # >0 outside the piece
    covered = float(np.mean(d <= 2.5e-4))
    bulge = 0.0
    if pieces:
        tm = trimesh.util.concatenate(pieces)
        on_pieces, _ = trimesh.sample.sample_surface(tm, n, seed=int(rng.integers(1 << 31)))
        sd = trimesh.proximity.signed_distance(mesh, on_pieces)          # >0 inside the part
        bulge = float(max(0.0, -sd.min()))
    vol = float(sum(p.volume for p in pieces) / max(mesh.volume, 1e-12))
    return {"surface_covered": round(covered, 4), "volume_ratio": round(vol, 4), "max_bulge_mm": round(bulge * 1e3, 3),
            "pieces": len(pieces)}


def cached_coverage(part, pieces: list[trimesh.Trimesh], settings: Decomp, n: int = 1000) -> dict:
    """``coverage`` of a part's decomposition, cached next to the decomposition (it is slow on large meshes)."""
    path = CACHE / f"{settings.key(part.sha256)}.coverage{n}.json"
    if path.exists():
        return json.loads(path.read_text())
    from .mjcf import decimate

    out = coverage(decimate(part.mesh(), 8000), pieces, n=n)      # a drawing-grade surface is precise enough here
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out
