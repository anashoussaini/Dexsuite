# ContactBench tasks: scripted experts

Each ContactBench task is a DexSuite env, `cb_<task>`, in `dexsuite/environments/single/contactbench/`. Each one
has a scripted expert in `scripts/contactbench/experts/<task>.py` and tests in `tests/contactbench/test_tasks_*.py`.

```bash
python scripts/contactbench/experts/turn_door_handle.py handle2 s10 u72 --episodes 3
```

The positional arguments are variant tokens. Each episode writes a verdict JSON to `outputs/contactbench/experts/`:
success, every success check, progress, and the peak wrist force.

## A task

Subclass `ContactBenchEnv` (`_base.py`) and register the class with `@register_cb_task`. Set the following:

- `TASK`, `NAME`, `WEB_ID`, `PAPER_ID`, `SKILLS` and `SUCCESS_CRITERION`: ContactBench's task. Copy the names
  and the criterion verbatim from the paper's Table C1 or the website.
- `AXES`: one `Axis` per ContactBench variation, with its tokens and default. The variant is part of the env
  name: `cb_<task>-<token>-<token>`. Tokens can come in any order, and an axis that is left out takes its default.
- `STAGES`: the task's stages, used for `info["progress"]`.
- `HORIZON`: control steps at 20 Hz.
- `GRIP_KP` and `GRIP_FORCE`: the finger drive. ContactBench's simulation sets these per task.
- `_build_scene`: add the kit objects with `self.add_part(cb.variant(...))`. Fixtures are fixed. Every file gets
  one movable root (`rooted_file`), so `place()` can move it each episode.
- `_reset_task`: set the start state. Draw any randomness from `self._rng`.
- `_track`: called every physics step. Record events here, for example "the leaf moved before the latch was out".
- `_criteria`: ContactBench's success criterion, split into named checks. Success means all of them pass.
- `_task_obs`: state observations of the task's parts.

The physics settings match the kit's validation: dt 2 ms, GJK, joint limits on, constraint time constant 2 dt. The
base also ramps the arm's joint targets across each control step (`SMOOTH_ARM`). A target that jumps at 20 Hz
puts tens of N through any part the gripper holds on the first physics step after the jump.

## An expert

An expert is a generator: `policy(env, pilot)` yields one action per control step, and `Episode.run` steps the
env. `Pilot` (`experts/_common.py`) plans in grasp-point coordinates. The grasp point is the midpoint between the
UMI's pads. The gripper's orientation is given by its approach and closing directions.

- `pilot.move(p0, p1, q, gap, seconds)`, then `pilot.reach(...)`: go there, and wait until the grasp point is
  within 0.7 mm and the wrist within 0.5 deg. While waiting, the arm's remaining tracking error is integrated into
  `pilot.trim`. The IK settles 2–5 mm off target, so without the trim the pads close off target and the arm then
  pushes the part.
- `pilot.close(p, q, gap_from, squeeze=N)`: close at 30 mm/s of gap until both pads touch, then hold N per finger.
  Use the gap command in `pilot.grip_gap` for the rest of the grasp.
- `pilot.give(dirs, ref=None)`: admittance along the given directions. The target moves with the measured
  gripper force, minus `ref`. Yield along every direction the grasped part cannot move. For a part turning about
  an axis, `pilot.arc_dirs(axis, centre, p)` gives the axis and the radius.
- `pilot.hand_force()`, `pilot.pad_forces()` and `pilot.gap_now()`: what a wrist force/torque sensor and the
  finger encoders read.

Lessons from `cb_turn_door_handle`:

1. The UMI's pads are 66 mm long along the approach, and the fingertips reach 35 mm past the pad centre
   (`pilot.tip_reach`). Check that the fingertips clear everything below the part you are gripping.
2. Close on an arm that has stopped moving, and squeeze with the force the task needs: enough to push or hold the
   part, low enough that the pads slip before they force something.
3. Command a jointed part's own path (an arc about its measured axis), lead the measured joint angle by a bounded
   amount, and yield across the path.
4. Keep the peak wrist force under 40 N: the paper counts the episodes whose peak goes over it.
   `info["peak_wrist_force_N"]` records the episode's peak, the gripper's net contact force averaged over 10 ms.

Every check uses measured state. An expert never sets the state of the scene or welds parts together.
