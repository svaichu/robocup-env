import math

import mujoco
import numpy as np
import pytest

from sml_env.robots import ROBOTINO3_XML, Robotino3
from sml_env.robots.robotino3 import BODY_RADIUS, body_twist, wheel_speeds


def test_wheel_kinematics_matches_the_ros_driver():
    # robotino_driver.cpp::kinematics (without the gear/rpm factor k): m1=(s3/2 vx - .5 vy - w d), m2=(vy - w d), m3=(-s3/2 vx - .5 vy - w d)
    # and motors[2]=m1, motors[0]=m2, motors[1]=m3
    vx, vy, wz, d, r = 0.4, -0.2, 0.7, 0.1826, 0.060
    m1 = (math.sqrt(3) / 2 * vx - 0.5 * vy - wz * d) / r
    m2 = (vy - wz * d) / r
    m3 = (-math.sqrt(3) / 2 * vx - 0.5 * vy - wz * d) / r
    assert wheel_speeds(vx, vy, wz) == pytest.approx([m2, m3, m1])
    assert body_twist(wheel_speeds(vx, vy, wz)) == pytest.approx([vx, vy, wz])


@pytest.fixture
def sim():
    model = mujoco.MjModel.from_xml_path(str(ROBOTINO3_XML))
    data = mujoco.MjData(model)
    return model, data, Robotino3(model)


def run(model, data, robot, seconds, **twist):
    for _ in range(int(seconds / model.opt.timestep)):
        robot.drive(data, **twist)
        mujoco.mj_step(model, data)


def test_mass_and_sensors(sim):
    model, data, robot = sim
    assert model.body_subtreemass[1] == pytest.approx(23.0)  # 20 kg body + 3 x 1 kg wheels, as in the PROTO
    assert model.nsensor == 16


def test_drives_in_the_body_frame(sim):
    model, data, robot = sim
    robot.set_pose(data, 0, 0, math.pi / 2)  # facing +y
    run(model, data, robot, 2.0, vx=0.5)
    x, y, yaw = robot.pose(data)
    assert (x, y) == pytest.approx((0, 1.0), abs=0.1) and yaw == pytest.approx(math.pi / 2, abs=1e-3)
    run(model, data, robot, 1.0, vy=0.5)  # strafe left of the robot = -x
    assert robot.pose(data)[0] == pytest.approx(-0.5, abs=0.1)
    assert robot.twist(data) == pytest.approx([0, 0.5, 0], abs=0.05)


def test_wheels_roll_with_the_base(sim):
    model, data, robot = sim
    run(model, data, robot, 1.0, vx=0.5)
    assert data.qvel[model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wheel1_joint")]] == pytest.approx(
        wheel_speeds(0.5, 0, 0)[1], rel=0.05
    )


def test_bumps_into_a_wall_and_ir_sees_it(sim):
    model, data, robot = sim
    # a wall 1 m ahead, as a static body next to the robot
    spec = mujoco.MjSpec.from_file(str(ROBOTINO3_XML))
    spec.worldbody.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 2, 0.5], pos=[1.0, 0, 0.5], contype=1, conaffinity=1)
    model = spec.compile()
    data = mujoco.MjData(model)
    robot = Robotino3(model)
    run(model, data, robot, 4.0, vx=0.5)
    x = robot.pose(data)[0]
    assert x == pytest.approx(0.95 - BODY_RADIUS, abs=0.03)  # stopped by the wall: the cylinder is solid
    ir = robot.ir_distances(data)
    assert ir[0] > 0 and ir[0] < 0.1  # ir1 faces forward, at the wall
    assert (ir[3:8] == 0.3).all()  # the ones facing away see nothing


def test_in_the_material_flow_arena():
    """The robot placed in the arena (floor, walls, shelves, boxes, bricks) drives, and the shelf blocks it."""
    from sml_env import material_flow as mf
    from sml_env.robots import attach_robotino

    spec_ = mujoco.MjSpec()
    mf.attach_arena(spec_)
    attach_robotino(spec_, prefix="r_")
    model = spec_.compile()
    data = mujoco.MjData(model)
    robot = Robotino3(model, "r_")
    robot.set_pose(data, 1.5, 8.0, math.pi / 2)  # in the aisle in front of duplo_1, facing it
    mujoco.mj_forward(model, data)
    run(model, data, robot, 6.0, vx=0.5)
    x, y, yaw = robot.pose(data)
    assert y == pytest.approx(mf.ARENA_Y - mf.SHELF_D - BODY_RADIUS, abs=0.05)  # pressed against the shelf's front edge, not through it
    assert np.isfinite(data.qpos).all()


def test_inertia_is_that_of_the_collision_cylinder(sim):
    model, data, robot = sim
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    m = 20.0
    assert model.body_inertia[body] == pytest.approx([m * (3 * 0.2266**2 + 0.276**2) / 12] * 2 + [m * 0.2266**2 / 2], rel=1e-3)


def test_turns_in_place_and_wheels_agree(sim):
    model, data, robot = sim
    run(model, data, robot, 2.0, wz=1.0)
    x, y, yaw = robot.pose(data)
    assert yaw == pytest.approx(2.0, abs=0.1) and (x, y) == pytest.approx((0, 0), abs=0.01)
    w = [data.qvel[model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"wheel{k}_joint")]] for k in range(3)]
    assert body_twist(w) == pytest.approx([0, 0, 1.0], abs=0.1)


def test_arm_model_has_a_lift_and_a_pinch_jaw():
    from sml_env.robots import ROBOTINO3_ARM_XML

    model = mujoco.MjModel.from_xml_path(str(ROBOTINO3_ARM_XML))
    robot = Robotino3(model)
    assert robot.has_lift and model.nsensor == 18 and model.nu == 8
    assert not Robotino3(mujoco.MjModel.from_xml_path(str(ROBOTINO3_XML))).has_lift


def test_arm_hooks_pinches_pulls_out_and_carries_a_eurobox():
    from sml_env import material_flow as mf
    from sml_env.robots import attach_robotino, hook_height
    from sml_env.robots.robotino3 import HOOK_STROKE

    spec_ = mujoco.MjSpec()
    mf.attach_arena(spec_)
    attach_robotino(spec_, prefix="r_", arm=True)
    model = spec_.compile()
    data = mujoco.MjData(model)
    robot = Robotino3(model, "r_")
    box = next(b for b in mf.all_boxes() if b.name.startswith("duplo_1") and b.z == mf.TIERS[0])  # bottom tier
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, box.name + "_b")
    slot = box.z + 0.115  # lower edge of the hand-hold of a 64/17 box
    robot.set_pose(data, box.x, 8.0, math.pi / 2)
    robot.set_lift(data, hook_height(slot))
    data.qpos[robot.lift_qadr] = hook_height(slot)
    mujoco.mj_forward(model, data)
    run(model, data, robot, 1.0)
    run(model, data, robot, 9.0, vx=0.15)  # bar into the slot, plate against the box
    robot.set_lift(data, hook_height(slot) + HOOK_STROKE)
    run(model, data, robot, 1.5)
    robot.pinch(data)
    run(model, data, robot, 1.0)
    assert robot.jaw_travel(data) == pytest.approx(0.027, abs=0.004)  # pad rests on the rim
    run(model, data, robot, 3.0, vx=-0.15)  # pulls the box off the shelf
    y0 = data.xpos[bid][1]
    assert y0 < box.y - 0.25
    robot.set_lift(data, 0.45)
    run(model, data, robot, 2.0)
    assert data.xpos[bid][2] > box.z + 0.05  # lifted
    run(model, data, robot, 4.0, vx=-0.3)  # carried while driving and turning
    run(model, data, robot, 2.0, wz=0.5)
    x, y, yaw = robot.pose(data)
    rel = data.xpos[bid][:2] - (x, y)
    assert np.hypot(*rel) == pytest.approx(0.57, abs=0.1) and data.xpos[bid][2] > box.z + 0.05
    assert math.atan2(rel[1], rel[0]) == pytest.approx(yaw, abs=0.25)  # still in front of the robot
