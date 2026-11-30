# sml-env

MuJoCo environments for the **RoboCup 2026 Smart Manufacturing League (SML)**, warehouse and workbench tracks, as task provider
`sml` for the [`robotenv`](https://pypi.org/project/robotenv/) package. Rules: *Embodied Autonomous Intelligence Workshop V2.0*
and [robocup-sml](https://github.com/robocup-sml). No existing MuJoCo environment for SML was found (checked Nov 2026).

```bash
pip install -e ".[dev]"          # pulls robotenv[env] from PyPI (torch, TorchRL, MuJoCo)
pytest
```

```python
import sml_env                                   # robotenv finds the provider through its entry point
from sml_env import make_cfg

cfg = make_cfg("workbench", stage="beginner", scenario="lifecycle", num_envs=4)   # or "warehouse"
env = cfg.build()                                # a batched TorchRL env, like any robotenv env
td = env.reset()                                 # td["task", "brick_pos"] (N, B, 3), ["task", "progress"] (N, 1)
```

Any robotenv robot works: `make_cfg(..., robot=robot, mount=Mount(...))` (arena coordinates, origin at the centre; the default is a
3-link arm in front of `workbench_1`).

## What is modelled

| | |
|---|---|
| Arena | 10 x 7.5 m, two mirrored sides, 14 stations with the ids of `eai_task_server` (A: 1-7, B: 8-14: 3 storage, 2 workbench, 1 hybrid, 1 customer) |
| Objects | Hollow, studded Duplo 2x2 / 4x2 bricks (ids 1-8; geometry from [WorkBenchMark/robot](https://github.com/WorkBenchMark/robot), `loose` or `plastic` clutch contact), batches (10-90), the 7 entry/beginner products (13, 34, 81, 241, 442, 462, 711) |
| Tasks | `Task`/`Order`/`Station` mirror `sml_messages`; built-in scenarios `entry`/`beginner` x `production`/`recycling`/`lifecycle` copied from `eai_task_server` |
| `sml/warehouse` | Progress = fraction of the bricks the orders need that sit on a workbench / hybrid surface of the chosen side |
| `sml/workbench` | Progress = fraction of orders done: PRODUCE = bricks stacked per recipe on a workbench, RECYCLE = product taken apart |
| Reward / success | reward = progress; success = progress 1 (`terminate_on_success` ends the episode) |

## Simplifications (all to revisit)

- Station positions and sizes are read off Fig. 12 of the rules (placeholders); stations are solid blocks, walls only on the perimeter.
- Bricks start pre-seated or loose on a surface. Dropping a brick onto studs does not reliably seat it (it jams on the stud tops, as in WorkBenchMark's model; a robot has to press it in), and the task only counts a brick as assembled when seated (within 2 mm). `plastic` needs dt 0.5 ms (`make_cfg` sets it). No Euroboxes yet.
- Advanced and expert tiers are not built in (the task server's advanced orders use ids that are not products); planning track not started.
- Only the chosen `side` gets bricks; the other side's stations stand empty. Fleets, penalties and time limits (`spec.time_limit_s`) are not enforced.
- A brick already on a hybrid station counts as delivered in the warehouse track.
- The default robot is a fixed arm. The mobile / humanoid robots (e.g. GR-3 from `gr3-humanoid`) are the next step.

![arena](docs/arena_top.png)

Brick geometry is adapted from WorkBenchMark/robot (Apache-2.0), see `NOTICE`.
