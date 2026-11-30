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

## Material Flow arena (v1, in progress)

A 14 x 10 m arena on a 1 m grid replaces the SML layout above (`src/sml_env/material_flow.py`; the old arena and its tasks are still
there until the new one has tasks of its own). v1 builds only the **Duplo shelves** and **Duplo Build** of the plan; everything else
(SMD, PCB, P&P, soldering, doors, gates, chargers, inner walls) is not built yet. Plan coordinates: origin bottom-left, x 0..14, y 0..10 m.

```python
import mujoco
from sml_env import material_flow as mf
from sml_env.robots import attach_robotino

spec = mf.build_spec()                    # floor, walls, shelves, Euroboxes, Duplo bricks, Duplo Build
attach_robotino(spec, prefix="r_")        # optional: the Robotino 3
model = spec.compile()
```

- **Eurobox** (`eurobox.py`): the standard 600 x 400 mm module, default 170 mm high (64/17), 3 mm walls, a hand-hold slot in each short
  wall, polypropylene density (about 1.8 kg). Free body, so a robot can pull it out. Heights 120 / 170 / 220 / 270 and the 400 x 300 and
  300 x 200 footprints are accepted. Simplified: no taper, stacking rim, ribs or feet.
- **Duplo shelves**: the three "Duplo" cells (1,9), (2,9), (1,3). Each is a 0.96 x 0.66 m bay with three boards (tops at 0.10 / 0.40 / 0.70 m)
  and two Euroboxes per board, short side with the hand-hold towards the robot (open side south), pushed against a rear rail. Brick
  contents are in `SHELVES` (two colours per shelf, top tier empty for returns). Each hollow, studded brick costs about 0.14 ms per step,
  so the counts are small (38 bricks, about 5 ms per step in total).
- **Duplo Build**: cells x 7..9, y 0..2. A 2 x 0.9 m table on the south wall, top at 0.75 m, with a parts box, a 24 x 24 stud Duplo
  baseplate (384 mm) and a product box in a row; the 2 x 1.1 m of floor in front is the robot's working area (marked red).

`python scripts/render_material_flow.py` writes `docs/material_flow_top.png` (plan view) and, with a GL backend
(`MUJOCO_GL=glfw xvfb-run -a ...`), `docs/material_flow_view.png`.

![plan](docs/material_flow_top.png)
![view](docs/material_flow_view.png)

## What is modelled (SML arena, old)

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
- The default robot is a fixed arm. The Robotino 3 (below) is a standalone MuJoCo model; it is not yet a robotenv robot provider, so `make_cfg(robot=...)` cannot take it. Humanoids (e.g. GR-3) are not started.

## Robotino 3 (the Carologistics RCLL robot)

The Festo Robotino 3 used by [Carologistics](https://github.com/carologistics) in the RoboCup Logistics League, converted from their
Webots setup ([`rcll_simulation_webots`](https://github.com/carologistics/rcll_simulation_webots)) to MuJoCo
(`src/sml_env/robots/assets/robotino3/`, regenerate with `python scripts/build_robotino3.py`; provenance in `NOTICE.md`).

```python
import mujoco
from sml_env.robots import ROBOTINO3_XML, Robotino3, attach_robotino

spec = mujoco.MjSpec(); scene.attach_arena(spec, params, bricks)      # or any MjSpec; ROBOTINO3_XML also loads on its own
attach_robotino(spec, prefix="r_")
model = spec.compile(); data = mujoco.MjData(model)
robot = Robotino3(model, "r_")
robot.set_pose(data, x, y, yaw)
robot.drive(data, vx=0.5, vy=0.0, wz=0.2)     # body-frame twist, like /cmd_vel; call every step
robot.pose(data), robot.twist(data), robot.ir_distances(data)
```

- Kept from the Webots PROTO: 20 kg body + 3 x 1 kg wheels, collision cylinder r 0.2266 m, h 0.276 m, wheels at 180 / -60 / +60 deg
  (r 0.1826 m from the axis, rolling radius 0.060 m), 9 Sharp IR sensors (30 cm), GPS / IMU / gyro / accelerometer, wheel position
  sensors, the visual meshes, and the wheel-speed kinematics of `robotino_driver.cpp` (checked against it in the tests).
- **Changed, on purpose:** the base is *holonomic by construction*. It moves on three joints (`base_x`, `base_y`, `base_yaw`) with velocity
  actuators, and the three wheel joints (`wheel0..2_joint`) spin consistently with the commanded twist but do not touch the floor.
  MuJoCo has no anisotropic friction, so real omni-wheel rollers would need a contact hack that makes the base slip and the speed
  noisy; the ROS controller gives the same result (a body twist). Wheel slip, motor limits other than the 10 m/s wheel cap, and the
  base's acceleration limits are therefore not modelled.
- Not included: the Sick lidars of the Webots world, the camera, a gripper (the repository has none: no gripper or
  puck handling in its 123 files), and the bumper switch.

![arena](docs/arena_top.png)

Brick geometry is adapted from WorkBenchMark/robot (Apache-2.0), see `NOTICE`.
