"""ContactBench tool tasks (``cb_tighten_screw_with_allen_key``, the other screw tasks and the wrench's nut tasks):
names, success checks, the wrench's planar-jaw asset, and the scripted experts.

Reference values: ContactBench's tasks 13-18 and its simulation's checks (``force_bench.appendix_tasks._allen_key``,
``_screwdriver_table``, ``_wrench_hook``): a tightened screw = seated after at least 24 mN m through the tool, then
less than 1 deg under 5 mN m each way; a loosened screw = backed off at least 180 deg after breaking the 20 mN m
preload, then more than 5 deg under 5 mN m each way; a tightened nut = seated after 30 mN m through the wrench, then
held within 1 deg while a 5 mN m torque-limited drag saturates; a loosened nut = backed off 90 deg after breaking the
20 mN m preload, then following the drag at least 30 deg at under half its cap.  The wrench's printed jaw: two flat
faces 16.10 mm apart, parallel to 0.01 deg, 10 deg off the shank.

Run: ``python -m pytest tests/contactbench/test_tasks_tools.py`` (CPU backend; building the scene is marked slow).
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

import torch  # noqa: E402

from dexsuite.environments.single.contactbench import tools  # noqa: E402
from dexsuite.environments.single.contactbench.tools import (  # noqa: E402
    DragProbe, HoldingProbe, LoosenNutWithWrench, LoosenScrewWithAllenKey, LoosenScrewWithScrewdriver,
    TightenNutWithWrench, TightenScrewWithAllenKey, TightenScrewWithScrewdriver, NutTask)

DEG = math.pi / 180
SCREW_TASKS = {
    "cb_tighten_screw_with_allen_key": TightenScrewWithAllenKey,
    "cb_loosen_screw_with_allen_key": LoosenScrewWithAllenKey,
    "cb_tighten_screw_with_screwdriver": TightenScrewWithScrewdriver,
    "cb_loosen_screw_with_screwdriver": LoosenScrewWithScrewdriver,
}
NUT_TASKS = {"cb_tighten_nut_with_wrench": TightenNutWithWrench, "cb_loosen_nut_with_wrench": LoosenNutWithWrench}


# ── names (no scene) ────────────────────────────────────────────────────────────────────────────────────────────────
def test_registered():
    from dexsuite.core.registry import ENV_REG

    for name in [*SCREW_TASKS, *NUT_TASKS]:
        assert name in ENV_REG


@pytest.mark.parametrize("name, n", [("cb_tighten_screw_with_allen_key", 2), ("cb_loosen_screw_with_allen_key", 1),
                                     ("cb_tighten_screw_with_screwdriver", 2),
                                     ("cb_loosen_screw_with_screwdriver", 1)])
def test_variant_names(name, n):
    names = SCREW_TASKS[name].variant_names()
    assert len(names) == n and len(set(names)) == n
    if n == 2:
        assert names == [f"{name}-l6p5", f"{name}-l7p5"]
    else:
        assert names == [name]


def test_ids_and_texts():
    for name, cls in [*SCREW_TASKS.items(), *NUT_TASKS.items()]:
        assert cls.TASK == name[3:]
        assert cls.WEB_ID == cls.PAPER_ID
        part = "nut" if "nut" in name else "screw"
        assert cls.SUCCESS_CRITERION.endswith(f"breaking contact with the {part}.")
        assert len(cls.STAGES) == 5
    assert (TightenNutWithWrench.WEB_ID, LoosenNutWithWrench.WEB_ID) == ("17", "18")
    assert TightenNutWithWrench.NAME == "Tighten nut with wrench" and LoosenNutWithWrench.NAME == "Loosen nut with wrench"


def test_nut_variant_names():
    assert TightenNutWithWrench.variant_names() == [f"cb_tighten_nut_with_wrench-{t}" for t in ("l7", "l8", "l9",
                                                                                                "llong")]
    assert LoosenNutWithWrench.variant_names() == ["cb_loosen_nut_with_wrench"]
    for bad in ("l6p5", "l10"):
        with pytest.raises(ValueError):
            TightenNutWithWrench.resolve_variant(bad)
    with pytest.raises(ValueError):
        LoosenNutWithWrench.resolve_variant("l7")


def test_every_bolt_has_an_installed_nut():
    """The nut starts at the thread's start: 6.5, 7.5, 8.5 and 9.1 turns above its seat."""
    turns = {"l7": 6.50, "l8": 7.51, "l9": 8.51}
    for token, n in turns.items():
        v = cb.installed("bolt", token, "nut")
        assert float(v.thread["disengage_turns"]) == pytest.approx(n, abs=0.01)
    v = cb.installed("toy_assembly_block", "", "bolt-llong-nut")
    assert float(v.thread["disengage_turns"]) == pytest.approx(9.07, abs=0.01)


def test_wrench_planar_jaw_asset():
    """The rebuilt prongs' inner faces lie on the printed jaw's planes: 16.10 mm apart, parallel, 10 deg off the
    shank (the kit's decomposition narrows the opening to 15.4 mm)."""
    import numpy as np
    import re

    root = cb.ROOT / "wrench"
    xml = (root / "wrench_planar_jaw.xml").read_text()
    off = np.array([float(x) for x in re.search(r'name="wrench_c00"[^>]*pos="([^"]+)"', xml).group(1).split()])
    n = np.array([math.cos(-80.0 * DEG), math.sin(-80.0 * DEG)])

    def verts(k):
        f = root / f"meshes/collision/wrench_planar_jaw/{k:02d}.obj"
        v = np.array([[float(x) for x in ln.split()[1:4]] for ln in f.read_text().splitlines() if ln.startswith("v ")])
        return v + off

    up, lo = verts(0) @ np.r_[n, 0.0], verts(1) @ np.r_[n, 0.0]
    gap = (up.min() - lo.max()) if up.mean() > lo.mean() else (lo.min() - up.max())
    assert gap * 1e3 == pytest.approx(16.10, abs=0.01)
    assert len(re.findall(r'<geom name="wrench_c\d+"', xml)) >= 20


def test_drag_probe():
    """The drag saturates on a part that holds, and a free part follows it at a small torque."""
    dt = 0.002
    held = DragProbe(1, "cpu", dt, torque=0.005, window=0.5)
    ready, q = torch.tensor([True]), torch.zeros(1)
    for _ in range(int(1.2 / dt)):
        held.step(ready, q)
    assert bool(held.done[0]) and float(held.tau_max[0].min()) == pytest.approx(0.005)
    free = DragProbe(1, "cpu", dt, torque=0.005, window=0.5)
    q, qd, inertia = torch.zeros(1), torch.zeros(1), 1.2e-6
    for _ in range(int(1.2 / dt)):
        tau = free.step(ready, q)
        qd = qd + float(tau[0] - 1.6e-5 * math.copysign(1.0, float(qd[0]) or 1.0)) / inertia * dt
        q = q + qd * dt
    assert bool(free.done[0])
    assert float(free.travel[0, 0]) > 25.0 * DEG and float(free.n_hi[0, 0]) <= 0.5 * float(free.n[0, 0])


def test_probe_coast_is_not_free_turning():
    """A loosened nut dragged at 60 deg/s runs on after the drag ends (loosen seed 1: 4.6 deg, 3.0 deg of it counted as
    turning without the tool): the probe is ``busy`` until the part is at rest, and not after."""
    dt = 0.002
    p = DragProbe(1, "cpu", dt, torque=0.005, window=0.5)
    ready = torch.tensor([True])
    q, qd, inertia, fric = torch.zeros(1), torch.zeros(1), 1.2e-6, 8e-6
    coast, busy_after = 0.0, []
    for k in range(int(2.0 / dt)):
        was = bool(p.running[0])
        tau = float(p.step(ready, q)[0])
        a = (tau - fric * math.copysign(1.0, float(qd[0]))) / inertia if abs(float(qd[0])) > 1e-6 or tau else 0.0
        qd_new = qd + a * dt
        if not tau and float(qd[0]) * float(qd_new[0]) <= 0.0:   # friction stops it
            qd_new = torch.zeros(1)
        qd = qd_new
        dq = qd * dt
        if was and not bool(p.running[0]):
            coast = 0.0
        if bool(p.done[0]):
            coast += abs(float(dq[0]))
            busy_after.append((bool(p.busy[0]), abs(float(dq[0]))))
        q = q + dq
    assert bool(p.done[0]) and coast > 2.0 * DEG
    assert all(b for b, d in busy_after if d > tools.COAST_STILL)          # every coasting step is the probe's
    assert not busy_after[-1][0]                                           # at rest: no longer busy


def test_jaw_seated_on_the_flats_counts_as_on_the_nut():
    """The free nut runs down under 2-4 mN of jaw contact (below TOUCH_N): for the nut, the jaw seated on the flats
    counts as on it; a screw's tool needs the contact force."""
    c = {"tool_part": torch.tensor([0.0, 0.004, 0.2, 0.0005])}       # N: the jaw drives the free nut with 2-4 mN
    seated = torch.tensor([True, False, False, False])
    assert NutTask.tool_on_part(None, c, seated).tolist() == [True, True, True, False]
    assert tools.ScrewTask.tool_on_part(None, c, seated).tolist() == [False, False, True, False]


@pytest.mark.parametrize("cls, variant, canonical", [
    (TightenScrewWithAllenKey, "", "cb_tighten_screw_with_allen_key-l6p5"),
    (TightenScrewWithAllenKey, "l7p5", "cb_tighten_screw_with_allen_key-l7p5"),
    (TightenScrewWithScrewdriver, "l7p5", "cb_tighten_screw_with_screwdriver-l7p5"),
    (LoosenScrewWithAllenKey, "", "cb_loosen_screw_with_allen_key"),
])
def test_variant_resolves(cls, variant, canonical):
    from dexsuite.environments.single.contactbench._base import canonical_name

    chosen = cls.resolve_variant(variant)
    assert canonical_name(cls.TASK, cls.AXES, chosen) == canonical


@pytest.mark.parametrize("cls, bad", [(TightenScrewWithAllenKey, "l8"), (TightenScrewWithAllenKey, "l6p5-l7p5"),
                                      (LoosenScrewWithAllenKey, "l7p5"), (TightenScrewWithScrewdriver, "long")])
def test_bad_variant(cls, bad):
    with pytest.raises(ValueError):
        cls.resolve_variant(bad)


def test_make_rejects_bad_variant_before_building():
    import dexsuite as ds

    with pytest.raises(ValueError, match="unknown variant token"):
        ds.make("cb_tighten_screw_with_allen_key-l9", robot=None, cameras=None, sim=None)


def test_every_screw_has_an_installed_pair():
    for token in tools.SCREWS.values:
        v = cb.installed("toy_assembly_block", "", f"screw-{token}")
        assert float(v.thread["disengage_turns"]) > 0.5


def test_holding_probe_sequence():
    """The probe pushes the loosening way for a window, then the tightening way, and records both."""
    dt = 0.01
    p = HoldingProbe(1, "cpu", dt, torque=0.005, window=0.1)
    ready = torch.tensor([True])
    q = torch.zeros(1)
    taus = []
    for k in range(25):
        q = q + (0.001 if k < 10 else -0.002)
        taus.append(float(p.step(ready, q)[0]))
    assert taus[0] == pytest.approx(0.005) and taus[12] == pytest.approx(-0.005)
    assert bool(p.done[0]) and taus[-1] == 0.0
    assert float(p.travel[0, 0]) > 0 and float(p.travel[0, 1]) > 0
    p.step(torch.tensor([False]), q)                       # leaving ready re-arms it
    assert int(p.state[0]) == HoldingProbe.IDLE


# ── the scene (slow) ────────────────────────────────────────────────────────────────────────────────────────────────
_ENVS: dict = {}


def _env(name):
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    from scripts.contactbench.experts._tools import make_tool_env

    if name not in _ENVS:
        _ENVS[name] = make_tool_env(name)
    return _ENVS[name]


@pytest.fixture(scope="module", autouse=True)
def _close_envs():
    yield
    for e in _ENVS.values():
        e.close()
    _ENVS.clear()


def np1(t):
    from scripts.contactbench.experts._common import np1 as _np1

    return _np1(t)


def _step_idle(env, n=2, gap=None):
    """Hold the hand still with the tool pinched (``gap`` None) or the fingers opened to ``gap``."""
    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    g = pilot.squeeze_gap(10.0, env.GRIP.width) if gap is None else gap
    info = {}
    for _ in range(n):
        _, _, _, _, info = env.step(pilot.action(pilot.grasp_now(), pilot.origin_q, g))
    return info


@pytest.mark.slow
@pytest.mark.parametrize("name", list(SCREW_TASKS))
def test_start_state(name):
    env = _env(name)
    env.reset(seed=3)
    info = _step_idle(env, 4)
    pads = np1(env.pads_on_tool())                          # (one env: both pads)
    assert pads.shape == (2,) and (pads > 0.5).all(), pads  # pinched by both pads
    squeeze = np1(env.squeeze_on_tool())                    # the drives commanded 10 N past the touch; the pads sink
    assert (squeeze > 5.0).all() and (squeeze < 12.0).all(), squeeze
    assert float(np1(env._c["tool_other"])[0]) < 0.05       # not on the table
    q = float(np1(env.part_q())[0])
    if env.TIGHTEN:
        turns = float(env.blk_v.thread["disengage_turns"])
        assert q == pytest.approx(turns * 2 * math.pi, abs=1 * DEG)
        assert info["task_name"] == f"{name}-l6p5"
    else:
        assert abs(q) < 0.5 * DEG and not bool(np1(env.released())[0])
        assert info["task_name"] == name
    c = {k: bool(np1(v)[0]) for k, v in info["criteria"].items()}
    assert c["tool_kept_in_hand"] and c["tool_off_fastener"]
    assert not any(v for k, v in c.items() if k not in ("tool_kept_in_hand", "tool_off_fastener")), c
    assert not bool(np1(info["success"])[0])


@pytest.mark.slow
def test_seated_by_setting_state_is_not_tightened():
    """A screw put on its seat directly (no torque through the tool) is neither tightened nor turned by the tool."""
    env = _env("cb_tighten_screw_with_allen_key")
    env.reset(seed=0)
    _step_idle(env, 2)
    cb.set_turns(env.blk.entity, env.blk_v, 0.0)
    info = _step_idle(env, 4)
    c = info["criteria"]
    assert bool(np1(env.seated())[0])
    assert not bool(c["screw_tightened"][0]) and not bool(c["turned_by_tool_in_hand"][0])
    assert not bool(np1(info["success"])[0])


@pytest.mark.slow
def test_backed_off_by_setting_state_is_not_loosened():
    env = _env("cb_loosen_screw_with_allen_key")
    env.reset(seed=0)
    _step_idle(env, 2)
    cb.set_turns(env.blk.entity, env.blk_v, 200.0 / 360.0)
    info = _step_idle(env, 4)
    assert not bool(info["criteria"]["screw_loosened"][0])
    assert not bool(np1(info["success"])[0])


def _run_probe(env, monkeypatch):
    """Let the task's holding test run on the state set up (the screw counted as done, the tool far above it)."""
    monkeypatch.setattr(env, "screw_done", lambda: torch.ones(env._B, dtype=torch.bool, device=env.device))
    _step_idle(env, int(3.0 / env.control_dt))
    assert bool(env.probe.done[0])
    return bool(np1(env.probe_passed())[0])


@pytest.mark.slow
def test_holding_test_tightened(monkeypatch):
    """Seated with a preload the screw holds against 5 mN m; seated without one it turns (the check fails)."""
    env = _env("cb_tighten_screw_with_allen_key")
    env.reset(seed=0)
    cb.set_turns(env.blk.entity, env.blk_v, 0.0)
    env.thread.reset(preload=0.020)
    assert _run_probe(env, monkeypatch)
    env.reset(seed=0)
    cb.set_turns(env.blk.entity, env.blk_v, 0.5 / 360.0)
    env.thread.reset(preload=0.0)
    assert not _run_probe(env, monkeypatch)


@pytest.mark.slow
def test_holding_test_loosened(monkeypatch):
    """Backed off 200 deg the screw turns freely under 5 mN m; seated with its preload it does not (fails)."""
    env = _env("cb_loosen_screw_with_allen_key")
    env.reset(seed=0)
    cb.set_turns(env.blk.entity, env.blk_v, 200.0 / 360.0)
    env.thread.reset(preload=0.0)
    assert _run_probe(env, monkeypatch)
    env.reset(seed=0)
    assert not _run_probe(env, monkeypatch)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["cb_tighten_nut_with_wrench-llong", "cb_loosen_nut_with_wrench"])
def test_nut_start_state(name):
    """The wrench pinched across its shank at the balance point (the jaw 45 mm from the grasp point), the nut at its
    thread's start (tighten) or seated with its preload (loosen), nothing touching the bolt or the block."""
    import numpy as np

    env = _env(name)
    env.reset(seed=3)
    info = _step_idle(env, 4)
    pads, squeeze = np1(env.pads_on_tool()), np1(env.squeeze_on_tool())
    assert (pads > 0.5).all() and (squeeze > 5.0).all() and (squeeze < 12.0).all(), (pads, squeeze)
    jaw, gp = np1(env.tool_tip()[0]), np1(env.hand_frame()[2])
    assert np.linalg.norm((gp - jaw)[:2]) == pytest.approx(0.0452, abs=0.0015)
    q = float(np1(env.part_q())[0])
    if env.TIGHTEN:
        assert q == pytest.approx(float(env.blk_v.thread["disengage_turns"]) * 2 * math.pi, abs=1 * DEG)
    else:
        assert abs(q) < 0.5 * DEG and not bool(np1(env.released())[0])
    c = {k: bool(np1(v)[0]) for k, v in info["criteria"].items()}
    assert c["tool_kept_in_hand"] and c["tool_off_fastener"] and c["wrench_clear_of_the_bolt"], c
    assert not bool(np1(info["success"])[0])


@pytest.mark.slow
def test_nut_seated_by_setting_state_is_not_tightened(monkeypatch):
    """A nut put on its seat directly is not tightened; seated with a preload it holds against the drag (which
    saturates), and backed off 120 deg it follows the drag."""
    env = _env("cb_tighten_nut_with_wrench-llong")
    env.reset(seed=0)
    _step_idle(env, 2)
    cb.set_turns(env.blk.entity, env.blk_v, 0.0)
    info = _step_idle(env, 4)
    assert bool(np1(env.seated())[0]) and not bool(info["criteria"]["nut_tightened"][0])
    env.reset(seed=0)
    cb.set_turns(env.blk.entity, env.blk_v, 0.0)
    env.thread.reset(preload=0.020)
    assert _run_probe(env, monkeypatch)
    env = _env("cb_loosen_nut_with_wrench")
    env.reset(seed=0)
    cb.set_turns(env.blk.entity, env.blk_v, 120.0 / 360.0)
    env.thread.reset(preload=0.0)
    assert _run_probe(env, monkeypatch)
    env.reset(seed=0)
    assert not _run_probe(env, monkeypatch)


@pytest.mark.slow
def test_dropped_tool_is_not_kept_in_hand():
    env = _env("cb_tighten_screw_with_screwdriver")
    env.reset(seed=0)
    _step_idle(env, 2)
    info = _step_idle(env, 30, gap=0.04)
    assert not bool(info["criteria"]["tool_kept_in_hand"][0])


@pytest.mark.slow
@pytest.mark.parametrize("name, tokens", [("cb_tighten_screw_with_allen_key", "l6p5"),
                                          ("cb_tighten_screw_with_allen_key", "l7p5"),
                                          ("cb_loosen_screw_with_allen_key", ""),
                                          ("cb_tighten_screw_with_screwdriver", "l6p5"),
                                          ("cb_tighten_screw_with_screwdriver", "l7p5"),
                                          ("cb_loosen_screw_with_screwdriver", ""),
                                          ("cb_tighten_nut_with_wrench", "l7"),
                                          ("cb_tighten_nut_with_wrench", "llong"),
                                          ("cb_loosen_nut_with_wrench", "")])
def test_expert_succeeds(name, tokens):
    import importlib

    from scripts.contactbench.experts._common import Episode

    X = importlib.import_module(f"scripts.contactbench.experts.{name[3:]}")
    task = f"{name}-{tokens}" if tokens else name
    env = _env(task)
    r = Episode(task, seed=0).run(X.policy, env=env)
    assert r["success"], r
    assert all(r["criteria"].values()), r
    assert r["peak_wrist_force_N"] < 40.0, r          # the paper's wrist-force limit


# ── C01 cb_assemble_toy_block: the Velcro switch and the nuts' capture (no scene) ───────────────────────────────────
def _asm():
    from dexsuite.environments.single.contactbench import assembly

    return assembly


class _HalfStub:
    """What the Velcro switch reads of the task: the free half's pose, how it lies, the table's force on it."""

    SIM_DT = 0.002

    def __init__(self, lift=0.0, tilt=0.0, force=4.0):
        self.lift, self.tilt, self.force, self.fixed = lift, tilt, force, None

    def free_half_pose(self):
        import numpy as np

        return np.zeros(3), np.eye(3)

    def lie_of(self, p, R):
        return self.lift, self.tilt

    def half_table_force(self):
        return self.force

    def fix_bottom_half(self, p, R):
        self.fixed = (p, R)
        return {"stub": True}


def _press(stub, seconds):
    v = _asm().Velcro(stub)
    for _ in range(int(round(seconds / stub.SIM_DT))):
        v.post_step()
    return v


def test_velcro_fires_lying_flat_and_pressed():
    assert _press(_HalfStub(), 0.202).fired
    assert not _press(_HalfStub(), 0.19).fired
    assert _press(_HalfStub(lift=0.0004, tilt=0.9 * DEG, force=3.0), 0.21).fired


@pytest.mark.parametrize("kw", [dict(lift=0.002), dict(lift=-0.002), dict(lift=0.0006), dict(tilt=3.0 * DEG),
                                dict(tilt=1.1 * DEG), dict(force=0.11), dict(force=2.9)],
                         ids=["2mm_high", "2mm_low", "0.6mm_high", "tilted_3deg", "tilted_1.1deg", "unpressed",
                              "2.9N"])
def test_velcro_does_not_fire(kw):
    stub = _HalfStub(**kw)
    v = _press(stub, 1.0)
    assert not v.fired and stub.fixed is None


def test_velcro_press_must_be_held():
    stub = _HalfStub()
    v = _asm().Velcro(stub)
    for k in range(400):                     # 0.8 s pressed, let go for one step every 0.15 s
        stub.force = 0.0 if k % 75 == 74 else 4.0
        v.post_step()
    assert not v.fired


class _NutStub:
    def __init__(self, pn, Rn):
        self.pn, self.Rn = pn, Rn

    def part_pose(self, part):
        return self.pn, self.Rn


def _nut_in(dx=0.0, dy=0.0, dz=0.0, flat=0.0, tilt=0.0, flip=False, k=0):
    """A nut standing on the table under the bottom half lying flat at yaw 30 deg, offset in the half's frame."""
    import numpy as np

    A = _asm()
    from dexsuite.environments.single.contactbench._base import TABLE_Z

    R = A.rz(np.array([30.0 * DEG]))[0]
    p = np.array([0.5, 0.0, TABLE_Z + A.FRAME_Z])
    c = np.array([A.HOLE_X[k] + dx, dy, -A.FRAME_Z + A.NUT_HALF + dz])
    Rn = R @ A.rz(np.array([flat]))[0] @ np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(tilt), -math.sin(tilt)], [0.0, math.sin(tilt), math.cos(tilt)]])
    if flip:
        Rn = Rn @ A.FLIP
    it = type("It", (), {"part": None})()
    return A.AssembleToyBlock.nut_in_pocket(_NutStub(p + R @ c, Rn), it, p, R, k)


def test_nut_capture_inside_the_pocket():
    for kw in (dict(), dict(k=1), dict(dx=0.00025), dict(dy=-0.00025), dict(flat=5.0 * DEG), dict(flat=-60.0 * DEG),
               dict(tilt=0.9 * DEG), dict(flip=True), dict(dz=-0.0004)):
        ok, m = _nut_in(**kw)
        assert ok, (kw, m)
    assert _nut_in(flip=True)[1]["flipped"]


@pytest.mark.parametrize("kw", [dict(dx=0.001), dict(dy=0.001), dict(dx=0.0004), dict(flat=7.0 * DEG),
                                dict(tilt=2.0 * DEG), dict(dz=-0.001), dict(dz=0.0003)],
                         ids=["1mm_off_x", "1mm_off_y", "0.4mm_off", "flats_7deg", "tilted_2deg", "1mm_low",
                              "0.3mm_proud"])
def test_nut_capture_outside_the_pocket(kw):
    ok, m = _nut_in(**kw)
    assert not ok, m


# ── C01 in the scene (slow) ─────────────────────────────────────────────────────────────────────────────────────────
def _c01_env():
    from dexsuite.utils.globals import set_device

    set_device("cpu")
    from scripts.contactbench.experts._bins import ARM
    from scripts.contactbench.experts._common import make_env

    if "c01" not in _ENVS:
        _ENVS["c01"] = make_env("cb_assemble_toy_block", arm=ARM)
    return _ENVS["c01"]


def _c01_stage(env, nut_off=(0.0, 0.0)):
    """Two free nuts standing on the table at the pockets' places of a bottom-half frame at (0.50, 0.0), yaw 90 deg,
    the second ``nut_off`` (m, half frame) off its pocket's axis; the free bottom half lowered over them, 0.3 mm
    above lying flat.  Returns the half's frame."""
    import numpy as np

    A = _asm()
    from dexsuite.environments.single.contactbench._base import TABLE_Z

    R = A.rz(np.array([0.5 * math.pi]))[0]
    p = np.array([0.50, 0.0, TABLE_Z + A.FRAME_Z])
    for k, it in enumerate(env.nuts[:2]):
        off = np.array([0.0, 0.0, 0.0]) if k == 0 else np.array([nut_off[0], nut_off[1], 0.0])
        c = p + R @ (np.array([A.HOLE_X[k], 0.0, -A.FRAME_Z + A.NUT_HALF + 0.0002]) + off)
        env._set_pose(it, c, R)
    env._set_pose(env.bottom, p + np.array([0.0, 0.0, 0.0003]), R)
    env._view_key = None
    return p, R


class _Press:
    """A hook pushing the free bottom half down with ``newtons`` at its centre of mass before every physics step,
    until the Velcro switch fires (the test's hand).  The push ramps up over ``ramp`` seconds as a hand's does: all
    at once, 4 N on the 11 g half takes it 1.5 mm down in one physics step, into the nuts under its pockets."""

    def __init__(self, env, newtons, ramp=0.1):
        self.env, self.n = env, float(newtons)
        self.link = env.bottom.entity.base_link.idx
        self.k, self.n_ramp = 0, max(1, int(round(ramp / env.SIM_DT)))

    def pre_step(self):
        env = self.env
        if self.n and not env.velcro.fired:
            self.k += 1
            f = torch.tensor([[0.0, 0.0, -self.n * min(1.0, self.k / self.n_ramp)]])
            if env.scene.n_envs > 0:
                f = f.reshape(1, 1, 3).repeat(env.scene.n_envs, 1, 1)
            env.scene.rigid_solver.apply_links_external_force(f, [self.link], ref="link_com")

    def post_step(self):
        pass


def _c01_press(env, newtons, seconds):
    """Hold the robot at home for ``seconds`` while the test's hand pushes the free bottom half down."""
    from scripts.contactbench.experts._common import Pilot

    pilot = Pilot(env)
    act = pilot.action(pilot.grasp_now(), pilot.origin_q, 0.08)
    h = _Press(env, newtons)
    env._hooks.insert(0, h)
    info = {}
    try:
        for _ in range(int(round(seconds / env.control_dt))):
            info = env.step(act)[4]
    finally:
        env._hooks.remove(h)
    return info


@pytest.mark.slow
def test_c01_start_state():
    """ContactBench's start: the screws and the nuts in their bins (free on the table), the halves and the tools on
    the table, no switch fired, nothing achieved."""
    import numpy as np

    from dexsuite.environments.single.contactbench._base import TABLE_Z

    env = _c01_env()
    env.reset(seed=0)
    info = _c01_press(env, 0.0, 0.5)
    screw_bin, nut_bin = env.bins
    assert len(env.screws) >= 2 and len(env.nuts) >= 2
    assert all(env.in_bin(it, screw_bin) for it in env.screws)
    assert all(env.in_bin(it, nut_bin) for it in env.nuts)
    for b in env.bins:
        o, R = env.bin_pose(b)
        assert b.entity.n_dofs == 6                               # a free body
        assert R[2, 2] > math.cos(3 * DEG) and abs(o[2] - TABLE_Z) < 0.002, (o, R)
    for it in (env.bottom, env.top, *env.tools):
        assert env.on_table(it) and env.speed(it) < 0.01, it.label
    lift, tilt = env.lie_of(*env.free_half_pose())
    assert abs(lift) < 0.5e-3 and tilt < 1 * DEG                # lying flat, but not pressed
    assert not env.velcro.fired and not any(h.armed for h in env.holes)
    c = {k: bool(np1(v)[0]) for k, v in info["criteria"].items()}
    # the robot at home touches nothing and is still: those two hold from the start
    assert not any(v for k, v in c.items() if k not in ("robot_stopped", "robot_released_block")), c
    assert not bool(np1(info["success"])[0])


def _c01_check_capture(env, rep, k):
    pk = rep["pockets"][k]
    assert pk is not None, rep
    assert pk["jump_mm"] < 0.5 and pk["jump_deg"] < 1.0, pk
    assert env.holes[k].armed and env.parked(next(it for it in env.nuts if it.label == pk["nut"]))


@pytest.mark.slow
def test_c01_velcro_in_the_scene():
    """Lying on the two nuts' places unpressed (its own weight): no switch.  Pressed with 4 N: the switch fires after
    0.2 s, the fixed half takes the free half's place, both nuts are captured, each jump under 0.5 mm and 1 deg."""
    import numpy as np

    env = _c01_env()
    env.reset(seed=0)
    p, R = _c01_stage(env)
    _c01_press(env, 0.0, 0.5)
    assert not env.velcro.fired
    pf, Rf = env.free_half_pose()
    _c01_press(env, 4.0, 0.5)
    assert env.velcro.fired, (env.velcro.press_n, env.lie_of(*env.free_half_pose()))
    rep = env.velcro.report
    assert 0.2 <= rep["t"] and rep["press_N"] >= 3.0, rep
    for k in range(2):
        _c01_check_capture(env, rep, k)
    pX, RX = env.fixed_half_pose()
    assert np.linalg.norm(pX - pf) < 0.5e-3 and float(np.trace(RX.T @ Rf)) > 1 + 2 * math.cos(1 * DEG)
    assert env.parked(env.bottom)


@pytest.mark.slow
def test_c01_velcro_does_not_capture_a_nut_off_its_axis():
    """The second nut 1 mm off its pocket's axis: it is not captured off the axis.  The half pressed onto it either
    does not lie flat (no switch), or the pocket's chamfer has pushed the nut onto the axis before the switch."""
    env = _c01_env()
    env.reset(seed=0)
    _c01_stage(env, nut_off=(0.001, 0.0))
    _c01_press(env, 4.0, 0.5)
    if not env.velcro.fired:
        lift, tilt = env.lie_of(*env.free_half_pose())
        assert abs(lift) > 0.5e-3 or tilt > 1 * DEG
        return
    rep = env.velcro.report
    _c01_check_capture(env, rep, 0)
    pk = rep["pockets"][1]
    assert pk is None or (pk["radial_mm"] <= 0.3 and pk["jump_mm"] < 0.5), rep


class _Spin:
    """A hook turning a free screw clockwise about a hole's axis at ``w`` rad/s (its speed set before every physics
    step) until the hole's thread start catches it (the test's hand)."""

    def __init__(self, hole, it, w):
        self.h, self.it, self.w = hole, it, w

    def pre_step(self):
        if not self.h.engaged.all():
            v = torch.zeros(6)
            v[3:] = torch.as_tensor(-self.w * self.h.axis_d[0], dtype=torch.float32)
            self.it.entity.set_dofs_velocity(v, list(range(6)))

    def post_step(self):
        pass


@pytest.mark.slow
def test_c01_thread_start_and_seated_by_setting_state_is_not_tightened():
    """After the switch: a free screw standing in hole 0 on the captured nut, turned clockwise, is caught by the
    thread start, the jump under 0.5 mm and 1 deg.  Its installed pair then put on the seat directly (no torque
    through a tool) is seated but not tightened."""
    import numpy as np

    from dexsuite.environments.single.contactbench.bins import quat_mat

    env = _c01_env()
    env.reset(seed=0)
    _c01_stage(env)
    _c01_press(env, 4.0, 0.5)
    assert env.velcro.fired and env.holes[0].armed
    h, it = env.holes[0], env.screws[0]
    pos, quat = h.installed_pose(np.array([h.z_dis + 0.001]), np.zeros(1))   # coaxial, 1 mm above the thread's end
    env._set_pose(it, pos[0], quat_mat(quat[0]))
    spin = _Spin(h, it, 4.0)
    env._hooks.insert(0, spin)
    try:
        for _ in range(40):                     # up to 2 s: 1.3 turns
            _c01_press(env, 0.0, env.control_dt)
            if h.engaged.all():
                break
    finally:
        env._hooks.remove(spin)
    assert h.engaged.all() and h.screw is it, {k: np.round(v, 4).tolist() for k, v in h.st["rel"].items() if k != "R"}
    assert float(h.jump_mm[0]) < 0.5 and float(h.jump_deg[0]) < 1.0
    h.set_q(np.zeros(1), np.arange(1))
    info = _c01_press(env, 0.0, 0.3)
    assert env.seated(0) and not env.tightened(0)
    assert not bool(np1(info["criteria"]["both_screws_tightened"])[0])
