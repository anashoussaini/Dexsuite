"""Contact sheets of the ContactBench kit as Genesis 0.4.3 loads it (the DexSuite assets, not the CAD).

    python -m scripts.assets.contactbench.render kit --out kit.png                 # every asset, default variant
    python -m scripts.assets.contactbench.render variants doorknob_module --match s5-u60 --out door.png
    python -m scripts.assets.contactbench.render kit --collision --out kit_collision.png   # the convex pieces

One scene holds every tile (one build); the camera moves from asset to asset.  Offscreen OpenGL through EGL.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

SPACING = 1.5          # m between tiles, so a neighbour never shows in a tile
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def file_bounds(path: Path) -> np.ndarray:
    """Axis-aligned bounds (2, 3) of every geom of an MJCF file in its own frame, at qpos0."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        pts = d.geom_xpos[g] + (c + signs * h) @ d.geom_xmat[g].reshape(3, 3).T
        lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
    return np.stack([lo, hi])


def placements(v) -> tuple[list[tuple[str, Path, np.ndarray]], np.ndarray]:
    """[(role, file, offset)] putting an assembly's roles in their CAD pose, and the union bounds."""
    out, lo, hi = [], np.full(3, np.inf), np.full(3, -np.inf)
    for role in v.roles:
        f = v.file(role)
        off = np.zeros(3)
        body = v.entry.get("bodies", {}).get(role)
        if v.kind == "assembly" and isinstance(body, dict) and "origin_cad" in body:
            off = np.asarray(body["origin_cad"], float)
        b = file_bounds(f) + off
        lo, hi = np.minimum(lo, b[0]), np.maximum(hi, b[1])
        out.append((role, f, off))
    return out, np.stack([lo, hi])


def label_of(v) -> str:
    return f"{v.asset}  {v.name}" if v.name else v.asset


def render(items, out: Path, *, cols: int = 6, tile: int = 420, collision: bool = False,
           azimuth: float = -50.0, elevation: float = 32.0, title: str | None = None) -> Path:
    import genesis as gs
    from PIL import Image, ImageDraw, ImageFont

    from dexsuite.utils import contactbench as cb

    gs.init(backend=gs.cpu, logging_level="warning")
    scene = gs.Scene(
        show_viewer=False,
        renderer=gs.renderers.Rasterizer(),
        vis_options=gs.options.VisOptions(show_world_frame=False, background_color=(0.96, 0.96, 0.96),
                                          ambient_light=(0.45, 0.45, 0.45), shadow=True),
    )
    scene.add_entity(gs.morphs.Plane(), surface=gs.surfaces.Plastic(color=(0.82, 0.83, 0.85)))
    tiles, failed = [], []
    for i, (asset, name) in enumerate(items):
        v = cb.variant(asset, name)
        c = np.array([(i % cols) * SPACING, -(i // cols) * SPACING, 0.0])
        roles, b = placements(v)
        shift = c - np.array([(b[0, 0] + b[1, 0]) / 2, (b[0, 1] + b[1, 1]) / 2, b[0, 2]])
        try:
            for role, f, off in roles:
                scene.add_entity(gs.morphs.MJCF(file=str(f), pos=tuple(shift + off)),
                                 vis_mode="collision" if collision else "visual")
        except Exception as e:  # noqa: BLE001 - a sheet shows what loads; a failure is listed, not fatal
            failed.append((label_of(v), f"{type(e).__name__}: {e}"))
            continue
        tiles.append((v, b + shift))
    cam = scene.add_camera(res=(tile, tile), fov=30, near=0.003, far=8.0, GUI=False)
    scene.build()

    font = ImageFont.truetype(FONT, 17)
    small = ImageFont.truetype(FONT, 14)
    strip = 46
    cols = max(1, min(cols, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    head = 44 if title else 0
    sheet = Image.new("RGB", (cols * tile, head + rows * (tile + strip)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((12, 10), title, fill=(20, 20, 20), font=ImageFont.truetype(FONT, 22))
    az, el = math.radians(azimuth), math.radians(elevation)
    view = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    for k, (v, b) in enumerate(tiles):
        centre = b.mean(0)
        radius = 0.5 * float(np.linalg.norm(b[1] - b[0]))
        dist = 1.15 * radius / math.sin(math.radians(30) / 2)
        cam.set_pose(pos=tuple(centre + dist * view), lookat=tuple(centre), up=(0, 0, 1))
        rgb = np.asarray(cam.render(rgb=True)[0])
        x, y = (k % cols) * tile, head + (k // cols) * (tile + strip)
        sheet.paste(Image.fromarray(rgb), (x, y))
        size_mm = (b[1] - b[0]) * 1e3
        draw.text((x + 8, y + tile + 4), label_of(v), fill=(20, 20, 20), font=font)
        draw.text((x + 8, y + tile + 25), f"{v.kind}   {size_mm[0]:.0f} x {size_mm[1]:.0f} x {size_mm[2]:.0f} mm",
                  fill=(90, 90, 90), font=small)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    for lab, err in failed:
        print("FAILED", lab, err)
    print(f"wrote {out} ({len(tiles)} tiles, {len(failed)} failed)")
    return out


def main(argv=None) -> None:
    from dexsuite.utils import contactbench as cb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["kit", "variants"])
    ap.add_argument("asset", nargs="?")
    ap.add_argument("--match", default="", help="variants: keep the names containing every '-' token of this")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--tile", type=int, default=420)
    ap.add_argument("--collision", action="store_true", help="draw the collision geometry instead of the visual")
    ap.add_argument("--title")
    a = ap.parse_args(argv)
    if a.what == "kit":
        items = [(k, cb.manifest()["assets"][k.replace("_", "-")]["default_variant"]) for k in cb.assets()]
    else:
        want = [t for t in a.match.split("-") if t]
        items = [(a.asset, n) for n in cb.variants(a.asset) if all(t in n.split("-") for t in want)]
    render(items, a.out, cols=a.cols, tile=a.tile, collision=a.collision, title=a.title)


if __name__ == "__main__":
    main()
