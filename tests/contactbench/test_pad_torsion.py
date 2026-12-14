"""The UMI pads' torsional friction (``_base.PadTorsion``), part of the pad model every ContactBench task shares.

Genesis 0.4.3 contacts have no torsion (no MuJoCo condim 4), so a part pinched at one point per pad turns freely about
the pinch axis.  ContactBench's simulation turns torsion on for that reason (force_bench ``rig.py``: condim 4,
mu_torsional 0.005 m, about the contact patch radius).  The base gives every pad contact the same law: for each pad
and each link it touches, the torque about the contact normal is at most ``PAD_TORSION_MU`` x N (N the pair's normal
force); below that the pad sticks (a spring-damper on the relative spin), at it the part slips; the link and the pad
get equal and opposite torques.

Checks, on parts pinched at reset in their tasks' scenes (bulb 2 in ``cb_install_light_bulb``, key 1 in
``cb_in_hand_repose``):

* the torque limit: under a slowly ramped torque about the pinch axis, bulb 2 turns less than 0.5 deg in the pinch
  below 0.9 mu N and slips by 1.1 mu N; the slip torque is within 10 % of mu N;
* gravity: bulb 2, pinched at its equator with its centre of mass above the pinch line, stays within 2 deg of
  upright for 3 s at the thread expert's squeeze (6 N per pad); without the torsion it tips over;
* stability: key 1 (1.4 g) pinched for 10 s gains no energy and settles (twist rate under 1 deg/s after 1 s);
* no contact, no torque: with the pads open there is no pair and nothing is applied;
* release: a stick wound up by a load that is gone, on key 1 held by its own contact patch, keeps its torque for the
  release's hold (50 ms) and then lets go of it (MuJoCo's velocity-level torsional friction keeps none); on a part
  that is not free it stays, and with the release off it stays locked;
* a reset forgets the pairs; the in-place torque write matches ``apply_links_external_torque``; two envs.

Run: ``python -m pytest tests/contactbench/test_pad_torsion.py`` (CPU backend; the scene tests are marked slow).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("genesis")

from dexsuite.utils import contactbench as cb  # noqa: E402

if not (cb.ROOT / "manifest.json").exists():
    pytest.skip("ContactBench assets not built (scripts/assets/contactbench/build.py)", allow_module_level=True)

from dexsuite.environments.single.contactbench._base import (  # noqa: E402
    PAD_TORSION_ALPHA, PAD_TORSION_BETA, PAD_TORSION_DEADBAND, PAD_TORSION_HOLD, PAD_TORSION_MU, PAD_TORSION_RELEASE,
    ContactBenchEnv)

DEG = math.pi / 180
BULB = "cb_install_light_bulb-bulb2-d50-t3"     # seed 0 tipped over in the thread expert's runs
KEY = "cb_in_hand_repose-key1"
SQUEEZE_BULB = 6.0                              # N per pad: the thread expert's squeeze (_threads.SQUEEZE_N)
SQUEEZE_KEY = 2.0                               # N per pad: key 1's start squeeze (in_hand.Held.squeeze)


# ── no scene ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_contactbench_coefficient():
    assert PAD_TORSION_MU == 0.005                  # m: ContactBench's mu_torsional (rig.py)
    assert ContactBenchEnv.PAD_TORSION_MU == PAD_TORSION_MU


def test_two_pad_update_is_deadbeat():
    """The stick of a part pinched by both pads, one physics step: tau = -(k phi + c w) on inertia I with
    k = 2 alpha I / dt^2, c = 2 beta I / dt, then phi += w dt.  In (phi, w dt) the step is a 2x2 map; it must be
    stable for the chosen constants (a + 2 b < 4, b < 2) and is deadbeat at a = b = 1."""
    a, b = 2 * PAD_TORSION_ALPHA, 2 * PAD_TORSION_BETA
    M = np.array([[1 - a, 1 - b], [-a, 1 - b]])
    assert a + 2 * b < 4 and 0 < b < 2
    assert max(abs(np.linalg.eigvals(M))) < 0.5
    x = np.array([1.0, 0.5])
    for _ in range(3):
        x = M @ x
    assert np.abs(x).max() < 1e-9


# ── the scenes (slow) ───────────────────────────────────────────────────────────────────────────────────────────────
_ENVS: dict = {}


def _env(task, n_envs=1):
    """The task's env, built once; the env built before it is closed first (one scene at a time)."""
    key = (task, n_envs)
    if key not in _ENVS:
        from dexsuite.utils.globals import set_device

        set_device("cpu")
        from scripts.contactbench.experts._common import make_env

        for e in _ENVS.values():
            e.close()
        _ENVS.clear()
        _ENVS[key] = make_env(task, n_envs=n_envs)
    return _ENVS[key]


@pytest.fixture(scope="module", autouse=True)
def _close_envs():
    yield
    for e in _ENVS.values():
        e.close()
    _ENVS.clear()


@pytest.fixture
def bulb_env():
    env = _env(BULB)
    yield env
    _unhook(env)


@pytest.fixture
def key_env():
    env = _env(KEY)
    yield env
    _unhook(env)


def np1(t):
    from scripts.contactbench.experts._common import np1 as _np1

    return _np1(t)


class _Probe:
    """A physics-step hook (``env._hooks``): an optional test torque ``tau`` (N m) about the pinch axis on the part,
    applied with ``apply_links_external_torque``, and a log of the part's twist in the pinch (rad, its spin relative
    to the pads about the pinch axis, integrated), that spin (rad/s) and the part's pairs' normal force (N)."""

    def __init__(self, env, link: int):
        self.env, self.link = env, link
        self.sol = env.scene.sim.rigid_solver
        self.pads = [env.robot.hand_ent.get_link(n).idx for n in env.robot.gripper.tactile_links]
        self.tau, self.theta, self.log = 0.0, 0.0, []

    def axis(self) -> np.ndarray:
        p = np1(self.sol.get_links_pos(self.pads)).reshape(-1, 3)
        return (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])

    def pre_step(self) -> None:
        if self.tau:
            self.sol.apply_links_external_torque(np.array([self.tau * self.axis()], dtype=np.float32), [self.link])

    def post_step(self) -> None:
        ang = np1(self.sol.get_links_ang([self.link, self.pads[0]])).reshape(-1, 3)
        w = float((ang[0] - ang[1]) @ self.axis())
        self.theta += w * self.env.scene.dt
        hook = self.env.pad_torsion
        last = hook.last if hook is not None else {}
        N = float(last["N"][last["link"] == self.link].sum()) if last else 0.0
        self.log.append((self.tau, self.theta, w, N, len(last.get("N", ())) if last else 0))

    def reset(self, envs_idx=None) -> None:
        pass

    def data(self, start: int = 0) -> np.ndarray:
        return np.array(self.log[start:], dtype=float).reshape(-1, 5)


def _probe(env) -> _Probe:
    part = getattr(env, "free", None) or getattr(env, "obj")
    pr = _Probe(env, part.entity.base_link.idx)
    env._hooks.append(pr)
    return pr


def _unhook(env) -> None:
    env._hooks[:] = [h for h in env._hooks if not isinstance(h, _Probe)]
    env.pad_torsion.alpha, env.pad_torsion.beta = PAD_TORSION_ALPHA, PAD_TORSION_BETA
    env.pad_torsion.release, env.pad_torsion.deadband = PAD_TORSION_RELEASE, PAD_TORSION_DEADBAND
    env.pad_torsion.hold = PAD_TORSION_HOLD


def _hold(env, pilot, steps: int, gap: float):
    """``steps`` control steps with the grasp target and the wrist where they are and a fixed finger command."""
    p, q = pilot.grasp_now(), pilot._wrist()[1]
    info = {}
    for _ in range(steps):
        _, _, _, _, info = env.step(pilot.action(p, q, gap))
    return info


def _start(env, newtons: float, seed: int = 0):
    """Reset, squeeze the part with ``newtons`` per pad and settle 0.5 s.  Returns the pilot, the probe and the gap
    command."""
    from scripts.contactbench.experts._common import Pilot

    env.reset(seed=seed)
    pilot = Pilot(env)
    pr = _probe(env)
    gap = pilot.squeeze_gap(newtons, pilot.gap_now())
    _hold(env, pilot, 10, gap)
    return pilot, pr, gap


@pytest.mark.slow
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_torque_limit(bulb_env, sign):
    """A torque ramped about the pinch axis to 1.6 mu N over 4 s: bulb 2 holds within 0.5 deg below 0.9 mu N, and
    slips (turns at more than 5 deg/s) at mu N within 10 %, by 1.1 mu N at the latest (measured: 0.37-0.39 deg at
    0.9 mu N, slip at 1.00-1.02 mu N)."""
    env = bulb_env
    pilot, pr, gap = _start(env, SQUEEZE_BULB)
    k0 = len(pr.log)
    lim0 = PAD_TORSION_MU * float(pr.data(k0 - 25)[:, 3].mean())
    assert lim0 > PAD_TORSION_MU * 2 * 4.0           # both pads on the bulb, about 5 N each
    p, q = pilot.grasp_now(), pilot._wrist()[1]
    k = 0
    while abs(pr.theta) < 10 * DEG and k * env.control_dt < 4.0:
        k += 1
        pr.tau = sign * 1.6 * lim0 / 4.0 * k * env.control_dt
        env.step(pilot.action(p, q, gap))
    pr.tau = 0.0
    d = pr.data(k0)
    tau, theta, w, N = sign * d[:, 0], sign * d[:, 1], sign * d[:, 2], d[:, 3]
    ratio = tau / np.maximum(PAD_TORSION_MU * N, 1e-9)
    below = ratio < 0.9
    assert below.any() and np.abs(theta[below]).max() < 0.5 * DEG
    moving = np.nonzero(np.abs(w) > 5 * DEG)[0]
    assert len(moving), "no slip by 1.6 mu N"
    i = int(moving[0])
    assert ratio[i] <= 1.1
    assert abs(ratio[i] - 1.0) < 0.1, ratio[i]


@pytest.mark.slow
def test_gravity_holds_bulb_2(bulb_env):
    """Bulb 2 pinched at its equator (its centre of mass 2.2-4.5 mm above the pinch line) at the thread expert's
    squeeze, held still for 3 s with the expert's own grip step: within 2 deg of upright throughout, and held in hand
    at the start; with the torsion off the same start tips over (42 deg in 0.3 s, measured)."""
    from scripts.contactbench.experts._common import Pilot
    from scripts.contactbench.experts._threads import Screwing

    env = bulb_env

    def run():
        env.reset(seed=0)
        s = Screwing(env, Pilot(env), lambda h: False)
        assert s.f_sq == SQUEEZE_BULB
        tilt, info = [], {}
        for _ in range(60):
            g = s.step()
            _, _, _, _, info = env.step(next(g))
            for _ in g:
                pass
            tilt.append(float(env.start.st["tilt"][0]))
        return np.array(tilt), info

    tilt, info = run()
    assert np.abs(tilt).max() < 2 * DEG, np.degrees(np.abs(tilt).max())
    assert bool(np1(info["criteria"]["held_in_hand_at_start"])[0])
    hook = env.pad_torsion
    try:
        env.pad_torsion = None
        tilt_off, _ = run()
    finally:
        env.pad_torsion = hook
    assert np.abs(tilt_off).max() > 20 * DEG


@pytest.mark.slow
def test_stability_light_key(key_env):
    """Key 1 (1.4 g) pinched at 2 N per pad for 10 s with the arm still: no energy gained (the mean square of its
    spin in the pinch over the last 5 s no larger than over 1-5 s) and no oscillation (its twist changes by less than
    1 deg/s over every 0.5 s window after the first second)."""
    env = key_env
    pilot, pr, gap = _start(env, SQUEEZE_KEY)
    assert env.pad_torsion.last and len(env.pad_torsion.last["N"]) >= 2   # both pads on the key
    _hold(env, pilot, 190, gap)
    d = pr.data()
    dt = env.scene.dt
    t = np.arange(len(d)) * dt
    theta, w = d[:, 1], d[:, 2]
    win = int(round(0.5 / dt))
    starts = range(int(round(1.0 / dt)), len(d) - win, win)
    rates = [abs(theta[i + win] - theta[i]) / 0.5 for i in starts]
    assert max(rates) < 1 * DEG, np.degrees(max(rates))
    early, late = np.mean(w[(t > 1.0) & (t <= 5.5)] ** 2), np.mean(w[t > 5.5] ** 2)
    assert late <= early + (0.1 * DEG) ** 2, (early, late)


@pytest.mark.slow
def test_wound_up_hook_releases(key_env):
    """A stick wound up by a load that has gone: key 1 pinched at 2 N per pad, both pairs' anchors set to 0.8 mu N
    the same way about the pinch axis and nothing outside the pads loading the key (physics steps only).  The key's
    contact patch holds it, so the springs' torque acts only against the pads' own contacts: it stays through the
    release's hold (50 ms, 25 physics steps), then falls to the release's deadband (2 % of mu N) within 10 more
    physics steps, and the key does not turn.  On a part that is not free (``free_part``: held by a joint as well)
    the release waits, and the wind-up stays; with the release off it stays locked at 0.8 mu N."""
    env = key_env
    _, pr, _ = _start(env, SQUEEZE_KEY)
    hook, part, dt = env.pad_torsion, env.obj.entity.base_link.idx, env.scene.dt

    def wind(frac):
        last, c = hook.last, pr.axis()
        for i in np.flatnonzero(last["link"] == part):
            b, p, lk = int(last["env"][i]), int(last["pad"][i]), int(last["link"][i])
            k = hook.alpha * float(last["I"][i]) / dt ** 2
            tau = frac * hook.mu * float(last["N"][i]) * math.copysign(1.0, float(np.asarray(last["normal"][i]) @ c))
            hook.anchors[(b * len(hook.pads) + p) * hook.L + lk] = -tau / k

    def torque():
        """The hooks' torque on the key about the pinch axis, and mu N."""
        last, c = hook.last, pr.axis()
        sel = last["link"] == part
        return float((last["tau"][sel] * (last["normal"][sel] @ c)).sum()), hook.mu * float(last["N"][sel].sum())

    def steps(n):
        out = []
        for _ in range(n):
            env._scene_step_with_robot_hooks()
            out.append(torque())
        return np.array(out)

    wind(0.8)
    th0 = pr.theta
    n_hold = round(hook.hold / dt)
    t = steps(n_hold + 10)
    lim = t[0, 1]
    assert (t[:n_hold, 0] > 0.75 * lim).all(), t[:, 0]   # the wound-up spring acts through the hold
    assert abs(t[-1, 0]) < 0.03 * lim, t[:, 0]           # and is let go within 10 steps after it
    assert abs(pr.theta - th0) < 0.01 * DEG
    print("wound-up hook, mN m:", np.round(1e3 * t[:, 0], 2).tolist(), "limit", round(1e3 * lim, 2))
    hook.free_part[part] = False                   # a part held by something else as well keeps its wind-up
    wind(0.8)
    t = steps(n_hold + 20)
    assert (t[:, 0] > 0.75 * t[:, 1]).all()
    hook.free_part[part] = True
    hook.release = 0.0
    wind(0.8)
    t = steps(100)
    assert (t[:, 0] > 0.75 * t[:, 1]).all()        # without the release the pads' contacts hold it locked


@pytest.mark.slow
def test_no_contact_no_torque(bulb_env):
    """Open the pads 6 mm a side and rise 60 mm: no pair, and the pads' hook writes nothing (every link's applied
    torque stays zero)."""
    from scripts.contactbench.experts._common import Pilot

    env = bulb_env
    env.reset(seed=0)
    pilot = Pilot(env)
    p, q, g = pilot.grasp_now(), pilot.origin_q, pilot.gap_now() + 0.012
    for k in range(30):
        env.step(pilot.action(p + np.array([0.0, 0.0, 0.06 * min(1.0, (k + 1) / 20)]), q, g))
    assert max(pilot.pad_forces()) == 0.0
    pr = _probe(env)
    for _ in range(4):
        env.step(pilot.action(p + np.array([0.0, 0.0, 0.06]), q, g))
    assert all(n == 0 for n in pr.data()[:, 4])
    from genesis.utils.misc import qd_to_torch

    sol = env.scene.sim.rigid_solver
    sol.clear_external_force()
    env.pad_torsion.pre_step()
    applied = np1(qd_to_torch(sol.links_state.cfrc_applied_ang, copy=True))
    sol.clear_external_force()
    assert env.pad_torsion.last == {} and np.abs(applied).max() == 0.0


@pytest.mark.slow
def test_reset_forgets_pairs(bulb_env):
    """After a pinch the pairs hold an anchor; a reset clears them and its own physics step applies nothing (the
    contacts it would read are from before the reset); the next step finds the pinch again."""
    from scripts.contactbench.experts._common import Pilot

    env = bulb_env
    _start(env, SQUEEZE_BULB)
    hook = env.pad_torsion
    assert hook.anchors
    env.reset(seed=1)
    assert hook.last == {} and not hook.anchors and not hook.fresh.any()
    pilot = Pilot(env)
    env.step(pilot.action(pilot.grasp_now(), pilot._wrist()[1], pilot.squeeze_gap(SQUEEZE_BULB, pilot.gap_now())))
    assert hook.last and len(hook.last["N"]) == 2


@pytest.mark.slow
def test_in_place_write_matches_api(bulb_env):
    """The hook's in-place write (zero-copy fields on the CPU) gives every link the same applied torque as
    ``apply_links_external_torque``."""
    from genesis.utils.misc import qd_to_torch

    env = bulb_env
    hook = env.pad_torsion
    if not hook.fast:
        pytest.skip("no zero-copy fields")
    sol = env.scene.sim.rigid_solver
    part, (left, right) = env.free.entity.base_link.idx, hook.pads.tolist()
    t1, t2 = np.random.default_rng(0).normal(size=(2, 3)) * 1e-3     # the part between both pads

    def field():
        return np1(qd_to_torch(sol.links_state.cfrc_applied_ang, copy=True)).copy()

    sol.clear_external_force()
    hook._apply([(0, part, left, *t1), (0, part, right, *t2)])
    fast = field()
    sol.clear_external_force()
    sol.apply_links_external_torque(np.array([t1 + t2, -t1, -t2], dtype=np.float32), links_idx=[part, left, right])
    api = field()
    sol.clear_external_force()
    assert np.abs(fast).max() > 0 and np.allclose(fast, api, atol=1e-9)


@pytest.mark.slow
def test_two_envs():
    """n_envs = 2, each env's own start (bulb 2 pinched at reset, held by the grip its reset set, physics steps
    only), a different torque about each env's pinch axis: 0.5 mu N in env 0, which holds (under 0.5 deg), and
    1.5 mu N in env 1, which slips (over 5 deg); both envs have their pairs."""
    import torch

    env = _env(BULB, n_envs=2)
    hook = env.pad_torsion
    assert hook.batched and hook.B == 2
    env.reset(seed=0)
    sol, part = env.scene.sim.rigid_solver, env.free.entity.base_link.idx
    for _ in range(100):
        env._scene_step_with_robot_hooks()
    last = hook.last
    assert set(last["env"].tolist()) == {0, 1} and (last["link"] == part).all()
    lim = np.array([PAD_TORSION_MU * last["N"][last["env"] == b].sum() for b in (0, 1)])
    scale = np.array([0.5, 1.5])

    class Twist:
        theta = np.zeros(2)

        def axes(self):
            p = np1(sol.get_links_pos(hook.pads.tolist())).reshape(2, 2, 3)
            c = p[:, 1] - p[:, 0]
            return c / np.linalg.norm(c, axis=-1, keepdims=True)

        def pre_step(self):
            tau = (scale * lim)[:, None] * self.axes()
            sol.apply_links_external_torque(torch.as_tensor(tau, dtype=torch.float32).reshape(2, 1, 3), [part])

        def post_step(self):
            ang = np1(sol.get_links_ang([part, int(hook.pads[0])])).reshape(2, 2, 3)
            self.theta = self.theta + ((ang[:, 0] - ang[:, 1]) * self.axes()).sum(-1) * env.scene.dt

        def reset(self, envs_idx=None):
            pass

    tw = Twist()
    env._hooks.append(tw)
    try:
        for _ in range(250):
            env._scene_step_with_robot_hooks()
    finally:
        env._hooks.remove(tw)
    assert abs(tw.theta[0]) < 0.5 * DEG, np.degrees(tw.theta)
    assert abs(tw.theta[1]) > 5 * DEG, np.degrees(tw.theta)
