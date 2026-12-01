# sml-env

MuJoCo environment of the **Material Flow arena** (14 x 10 m, 1 m grid, Duplo workpieces in standard Euroboxes), as task provider `sml`
for the [`robotenv`](https://pypi.org/project/robotenv/) package. The workpieces (Duplo bricks, products) follow the RoboCup 2026
Smart Manufacturing League rules (*Embodied Autonomous Intelligence Workshop V2.0*, [robocup-sml](https://github.com/robocup-sml)).

```bash
pip install -e ".[dev]"          # pulls robotenv[env] from PyPI (torch, TorchRL, MuJoCo)
pytest
```

```python
import sml_env                                   # robotenv finds the provider through its entry point
from sml_env import make_cfg

cfg = make_cfg("duplo_build", product=34, num_envs=4)   # build a battery (blue under yellow) on the Duplo Build baseplate
env = cfg.build()                                # a batched TorchRL env, like any robotenv env
td = env.reset()                                 # td["task", "brick_pos"] (N, B, 3), ["task", "progress"] (N, 1)
```

Any robotenv robot works: `make_cfg(..., robot=robot, mount=Mount(...))` in plan coordinates (the default is a 3-link arm at the front
edge of the Duplo Build table).

## Task `sml/duplo_build`

Take bricks out of the Euroboxes on the Duplo shelves and assemble `product` (any of 13, 34, 81, 241, 442, 462, 711; `spec.PRODUCTS`) on
the baseplate of Duplo Build. Progress is the fraction of the product's bricks seated in the recipe (bottom brick upright on the baseplate
within 2 mm of its seated height, the others at their stud offsets within 2 mm; any brick of the right colour and size counts); reward =
progress; success = progress 1. A brick resting on the stud tops (4 mm too high) is not seated: a robot has to press it in. Boxes and
bricks are reset to their shelves; `brick_jitter` (at most 4 mm) moves the bricks inside the boxes. Brick contact: `loose` (rigid,
friction) or `plastic` (clutch fit, needs dt 0.5 ms, which `make_cfg` sets).

## The arena (v1, in progress)

A 14 x 10 m arena on a 1 m grid (`src/sml_env/material_flow.py`). It is the only arena of this repository. v1 builds only the **Duplo shelves** and **Duplo Build** of the plan; everything else
(SMD, PCB, P&P, soldering, doors, gates, chargers, inner walls) is not built yet. Plan coordinates: origin bottom-left, x 0..14, y 0..10 m.

```python
import mujoco
from sml_env import material_flow as mf
from sml_env.robots import attach_robotino

spec = mf.build_spec()                    # floor, walls, shelves, Euroboxes, Duplo bricks, Duplo Build (or mf.attach_arena(your_spec))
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


## Simplifications (all to revisit)

- Shelf, table and box placements and dimensions are placeholders read off the plan. Only the Duplo shelves and Duplo Build exist; the
  rest of the plan (SMD, PCB, P&P, soldering, doors, gates, chargers, inner walls) is not built yet.
- Bricks start loose in the boxes. Dropping a brick onto studs does not reliably seat it (it jams on the stud tops, as in
  WorkBenchMark's model).
- No orders, time limits or penalties; fleets are not modelled.
- The default robot is a fixed arm. The Robotino 3 (below) is a standalone MuJoCo model, not yet a robotenv robot provider, so
  `make_cfg(robot=...)` cannot take it.

## Robotino 3 (the Carologistics RCLL robot)

The Festo Robotino 3 used by [Carologistics](https://github.com/carologistics) in the RoboCup Logistics League, converted from their
Webots setup ([`rcll_simulation_webots`](https://github.com/carologistics/rcll_simulation_webots)) to MuJoCo
(`src/sml_env/robots/assets/robotino3/`, regenerate with `python scripts/build_robotino3.py`; provenance in `NOTICE.md`).

```python
import mujoco
from sml_env import material_flow as mf
from sml_env.robots import ROBOTINO3_XML, Robotino3, attach_robotino

spec = mujoco.MjSpec(); mf.attach_arena(spec)      # or any MjSpec; ROBOTINO3_XML also loads on its own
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


### Robotino 3 with a hook lift and pinch jaw (`robotino3_arm.xml`)

![Robotino carrying a Eurobox](docs/robotino_arm_a.png)
![The lift mounted on the Robotino](docs/robotino_arm_c.png)

A copy of the robot for handling Euroboxes, with two sliding joints on the front. `lift_joint` (0.17 to 0.92 m, the height of the hook's
underside above the floor; position actuator `lift_motor`, gravity-compensated) carries a plate with a small flat hook (a 70 mm wide bar
and a tooth, 20 mm in front of the plate), narrower than the 120 mm hand-hold slot of a box. `jaw_joint` (`jaw_motor`, up to 80 N) lowers
a pad onto the box's top rim and pinches it against the bar.

```python
attach_robotino(spec, prefix="r_", arm=True)         # or MjModel.from_xml_path(ROBOTINO3_ARM_XML)
robot = Robotino3(model, "r_")
robot.set_lift(data, hook_height(slot_bottom))       # bar level with the slot's lower edge (box z + 0.115 for a 64/17 box)
robot.drive(data, vx=0.15)                           # until the plate touches the box's front wall; the bar is in the slot
robot.set_lift(data, hook_height(slot_bottom) + HOOK_STROKE)   # 20 mm up: the bar meets the rim, the tooth is behind the wall
robot.pinch(data)                                    # the jaw clamps the rim; robot.jaw_travel(data) is ~0.027 m when it holds
robot.drive(data, vx=-0.15)                          # the box slides out of the shelf
robot.set_lift(data, 0.45)                           # raise it, then drive and turn: it stays on the hook
robot.pinch(data, False)                             # release
```

The plate sits 0.265 m in front of the axis, so with the base against a shelf's front edge it just touches the front wall of a box
pushed against the rear rail. The plate keeps the hanging box from swinging; the box still sags a little on the hook. Simplifications:
the guide posts run down the front flank of the body (foot bracket on top) and the carriage sliders overlap the collision-only body cylinder slightly; the clamp is a plain
friction pinch, not a latch. `scripts/render_robotino_arm.py` renders the pictures. Regenerate the model with
`python scripts/build_robotino3.py` (`--arm-only` rewrites just this file, without a download).

Brick geometry is adapted from WorkBenchMark/robot (Apache-2.0), see `NOTICE`.
