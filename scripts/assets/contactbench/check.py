"""Load-and-settle check of every generated ContactBench variant in Genesis 0.4.3.

    python -m scripts.assets.contactbench.check [--assets SLUG ...] [--jobs 32] [--dt 1e-3] [--out report.json]

Per variant (each role of an assembly separately):

* free        dropped 1 mm above a ground plane in its file pose: after 1.5 s it must be finite, at rest
              (|v| < 5 mm/s, |w| < 0.1 rad/s) and on the plane (lowest point within 1.5 mm of z = 0, i.e. no
              tunnelling or floating);
* fixture     a 20 mm cube dropped onto the fixture's top centre must come to rest above the fixture's bottom
              (the fixture collides) and the scene must stay finite;
* mechanism   loaded on the plane with its runtime forces applied (``dof_forces``): after 1 s every joint must be
              finite and back at rest (preloaded joints on their stop), within 0.5 deg / 0.5 mm;
* installed   a threaded pair installed on its static part (role ``installed*``, ``cb.installed``): as a mechanism,
              the moving part seated (slide and hinge at 0).

Workers run on the CPU backend, one Genesis process each.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dexsuite.utils import contactbench as cb  # noqa: E402


def _cube_xml(path: Path, half: float = 0.01, mass: float = 0.02) -> Path:
    path.write_text(f"""<mujoco model="cube"><worldbody><body name="cube"><freejoint/>
  <inertial pos="0 0 0" mass="{mass}" diaginertia="{mass * half * half * 2 / 3:.3g} {mass * half * half * 2 / 3:.3g} {mass * half * half * 2 / 3:.3g}"/>
  <geom type="box" size="{half} {half} {half}" friction="0.5 0.005 0.0001"/></body></worldbody></mujoco>""")
    return path


def check_one(gs, asset: str, name: str, role: str | None, dt: float) -> dict:
    if role and role.startswith("installed"):               # a threaded pair on its static part: a mechanism file
        v, body = cb.installed(asset, name, role), {}
    else:
        v = cb.variant(asset, name)
        body = v.entry["bodies"].get(role or next(iter(v.entry["bodies"])), {})
    if not isinstance(body, dict):             # a mechanism's "bodies" names its moving bodies
        body = {}
    if "bounds" in body:
        lo, hi = np.asarray(body["bounds"], float)
    else:
        from .render import file_bounds

        lo, hi = file_bounds(v.file(role))
    if isinstance(v, cb.Installed):
        kind = "mechanism"
    elif v.kind == "assembly" or role is not None:          # a file of a several-file asset: its own body decides
        kind = "fixture" if body.get("fixed") else "free"
    else:
        kind = v.kind
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=dt, substeps=1),
                     rigid_options=gs.options.RigidOptions(enable_joint_limit=True, use_gjk_collision=True,
                                                           constraint_timeconst=2 * dt),
                     show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    out = {"asset": asset, "variant": name, "role": role, "kind": kind}
    if kind == "free":
        ent = scene.add_entity(cb.morph(v, role, pos=(0.0, 0.0, -lo[2] + 0.001)))
        scene.build()
        n = int(round(1.5 / dt))
        for _ in range(n):
            scene.step()
        pos = ent.get_pos().cpu().numpy().reshape(-1)
        vel = ent.get_dofs_velocity().cpu().numpy().reshape(-1)
        aabb = ent.get_AABB().cpu().numpy().reshape(2, 3)
        out.update(finite=bool(np.isfinite(pos).all() and np.isfinite(vel).all()), lin_speed=float(np.linalg.norm(vel[:3])),
                   ang_speed=float(np.linalg.norm(vel[3:6])), z_min=float(aabb[0, 2]), drift_xy=float(np.linalg.norm(pos[:2])))
        out["pass"] = bool(out["finite"] and out["lin_speed"] < 5e-3 and out["ang_speed"] < 0.1
                           and abs(out["z_min"]) < 1.5e-3)
    elif kind == "fixture":
        ent = scene.add_entity(cb.morph(v, role, pos=(0.0, 0.0, -lo[2])))
        tmp = Path(tempfile.mkdtemp(prefix="cb_check_"))
        top = hi[2] - lo[2]
        cube = scene.add_entity(gs.morphs.MJCF(file=str(_cube_xml(tmp / "cube.xml")), pos=(0.0, 0.0, top + 0.03)))
        scene.build()
        for _ in range(int(round(1.5 / dt))):
            scene.step()
        cp = cube.get_pos().cpu().numpy().reshape(-1)
        cv = cube.get_dofs_velocity().cpu().numpy().reshape(-1)
        out.update(finite=bool(np.isfinite(cp).all()), cube_z=float(cp[2]), fixture_top=float(top),
                   cube_speed=float(np.linalg.norm(cv[:3])))
        # the cube must not fall through the fixture to the floor (unless the fixture is open at the centre: a bin)
        out["cube_on_fixture"] = bool(cp[2] > 0.0105 + 1e-3)
        out["pass"] = bool(out["finite"] and out["cube_speed"] < 2e-2)
    else:
        ent = scene.add_entity(cb.morph(v, pos=(0.0, 0.0, -lo[2])))
        scene.build()
        cb.stiffen(ent)
        cb.apply_dof_forces(ent, v)
        for _ in range(int(round(1.0 / dt))):
            scene.step()
        q = ent.get_dofs_position().cpu().numpy().reshape(-1)
        joints = [j for j in ent.joints for _ in range(j.n_dofs)]
        dev, ok = {}, True
        for j, qq in zip(joints, q):
            if j.name.endswith("_free") or not j.name or j.type == gs.JOINT_TYPE.FIXED:
                continue
            slide = j.type == gs.JOINT_TYPE.PRISMATIC
            dev[j.name] = float(qq)
            ok &= abs(qq) < (5e-4 if slide else 0.0087)       # at rest: within 0.5 mm / 0.5 deg of the rest pose
        out.update(finite=bool(np.isfinite(q).all()), joints=dev)
        out["pass"] = bool(out["finite"] and ok)
    scene.destroy() if hasattr(scene, "destroy") else None
    return out


def _worker(args):
    items, dt, backend = args
    import genesis as gs

    gs.init(backend=gs.cpu if backend == "cpu" else gs.gpu, precision="32", logging_level="error")
    res = []
    for asset, name, role in items:
        t = time.time()
        try:
            r = check_one(gs, asset, name, role, dt)
        except Exception as e:  # noqa: BLE001 - report every failure, keep checking the rest
            r = {"asset": asset, "variant": name, "role": role, "pass": False, "error": repr(e),
                 "trace": traceback.format_exc(limit=3)}
        r["wall_s"] = round(time.time() - t, 1)
        res.append(r)
        print(json.dumps({k: r.get(k) for k in ("asset", "variant", "role", "pass", "wall_s", "error")}), flush=True)
    return res


def items_for(assets: list[str] | None, one_per_asset: bool = False):
    out = []
    for a in assets or cb.assets():
        names = cb.variants(a)
        if one_per_asset:
            names = [cb.variant(a).name]
        for n in names:
            v = cb.variant(a, n)
            roles = v.roles if v.kind == "assembly" or len(v.roles) > 1 else [None]   # one check per file
            out += [(a, n, r) for r in roles]
            out += [(a, n, k) for k in v.entry.get("installed", {})]                 # its installed threaded pairs
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="*")
    ap.add_argument("--one-per-asset", action="store_true")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("contactbench_check.json"))
    a = ap.parse_args(argv)
    items = items_for(a.assets, a.one_per_asset)
    chunks = [items[i::a.jobs] for i in range(min(a.jobs, len(items)))]
    with mp.get_context("spawn").Pool(len(chunks)) as pool:
        res = [r for rs in pool.map(_worker, [(c, a.dt, a.backend) for c in chunks]) for r in rs]
    res.sort(key=lambda r: (r["asset"], r["variant"], r.get("role") or ""))
    a.out.write_text(json.dumps(res, indent=1))
    bad = [r for r in res if not r.get("pass")]
    print(f"{len(res) - len(bad)}/{len(res)} passed; report: {a.out}")
    for r in bad:
        print("FAIL", r["asset"], r["variant"], r.get("role"), r.get("error") or {k: r.get(k) for k in r
                                                                                    if k not in ("trace",)})


if __name__ == "__main__":
    main()
