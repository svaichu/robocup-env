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


def test_in_the_sml_arena():
    """The robot placed in the real arena (floor, walls, stations, bricks) drives, and the station blocks it."""
    from sml_env import scene, spec as sml_spec
    from sml_env.params import SmlParams
    from sml_env.robots import attach_robotino

    params = SmlParams(name="workbench", stage="entry", scenario="production", side="a")
    _, bricks = scene.plan_bricks(params)
    spec_ = mujoco.MjSpec()
    scene.attach_arena(spec_, params, bricks)
    attach_robotino(spec_, prefix="r_")
    model = spec_.compile()
    data = mujoco.MjData(model)
    robot = Robotino3(model, "r_")
    wb = next(s for s in sml_spec.arena_layout() if s.name == "side_a_workbench_1")
    robot.set_pose(data, wb.x, wb.y - 1.5, math.pi / 2)  # in front of workbench_1, facing it
    mujoco.mj_forward(model, data)
    run(model, data, robot, 6.0, vx=0.5)
    x, y, yaw = robot.pose(data)
    assert y == pytest.approx(wb.y - scene.HALF_Y - BODY_RADIUS, abs=0.05)  # pressed against the station edge, not through it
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
