"""Material Flow arena v1: Duplo shelves, Euroboxes, Duplo Build."""

import math

import pytest

from sml_env import eurobox as eb, material_flow as mf


def test_eurobox_is_the_standard_module():
    assert (eb.LENGTH, eb.WIDTH) == (0.6, 0.4) and eb.HEIGHT in eb.HEIGHTS
    with pytest.raises(ValueError):
        eb.Eurobox(height=0.15)
    with pytest.raises(ValueError):
        eb.Eurobox(length=0.5, width=0.5)


def test_shelves_stand_in_the_duplo_cells_facing_the_robot_side():
    assert [s.cell for s in mf.SHELVES] == [(1, 9), (2, 9), (1, 3)]
    for s in mf.SHELVES:
        x, y, yaw = s.pose()
        assert mf.cell_of(x, y) == s.cell  # inside its cell
        assert abs(x - (s.cell[0] + 0.5)) <= mf.CELL / 2 - mf.SHELF_W / 2 + 1e-9 and abs(y - (s.cell[1] + 0.5)) <= mf.CELL / 2 - mf.SHELF_D / 2 + 1e-9
        assert math.isclose(yaw, mf.FACING["S"])
    top = mf.SHELVES[0].pose()
    assert math.isclose(top[1] + mf.SHELF_D / 2, mf.ARENA_Y)  # back flush with the north wall


def test_boxes_fit_on_their_boards():
    for s in mf.SHELVES:
        x, y, yaw = s.pose()
        c, sn = math.cos(yaw), math.sin(yaw)
        for b in mf.shelf_boxes(s):
            lx, ly = (b.x - x) * c + (b.y - y) * sn, -(b.x - x) * sn + (b.y - y) * c  # into the bay frame
            assert abs(lx) + eb.LENGTH / 2 <= mf.SHELF_D / 2 - mf.RAIL_T + 1e-9  # clear of the rear rail, within the depth
            assert abs(ly) + eb.WIDTH / 2 <= mf.SHELF_W / 2 - mf.POST + 1e-9
    names = [b.name for b in mf.all_boxes()]
    assert len(names) == len(set(names)) == 3 * 6 + 2


def test_bricks_start_inside_their_box():
    boxes = {b.name: b for b in mf.all_boxes()}
    parts = mf.plan_parts()
    assert [p.index for p in parts] == list(range(len(parts))) and parts
    for p in parts:
        b = boxes[p.box]
        c, s = math.cos(b.yaw), math.sin(b.yaw)
        lx, ly = (p.pos[0] - b.x) * c + (p.pos[1] - b.y) * s, -(p.pos[0] - b.x) * s + (p.pos[1] - b.y) * c
        ix, iy = eb.Eurobox().inner
        assert abs(lx) < ix / 2 - 0.03 and abs(ly) < iy / 2 - 0.015
        assert p.pos[2] > b.z + eb.FLOOR


def test_duplo_build_sits_in_its_four_cells_with_room_on_the_table():
    b = mf.build_station()
    assert (b.x0, b.x1) == (7.0, 9.0) and b.y0 == 0.0
    xs = sorted([bx.x for bx in b.boxes] + [b.plate[0]])
    for lo, hi, w in ((xs[0], xs[1], (eb.LENGTH + mf.PLATE) / 2), (xs[1], xs[2], (mf.PLATE + eb.LENGTH) / 2)):
        assert hi - lo > w  # no overlap, a gap remains
    assert xs[0] - eb.LENGTH / 2 > b.x0 and xs[2] + eb.LENGTH / 2 < b.x1


def test_all_hollow_brick_counts_fit():
    with pytest.raises(ValueError):
        mf._grid(1, 500)


mujoco = pytest.importorskip("mujoco")


def _settle(model, data, steps):
    for _ in range(steps):
        mujoco.mj_step(model, data)


def test_spec_compiles_and_everything_stays_put():
    model = mf.build_spec().compile()
    data = mujoco.MjData(model)
    _settle(model, data, 300)
    for b in mf.all_boxes():
        pos = data.xpos[model.body(f"{b.name}_b").id]
        assert abs(pos[0] - b.x) < 0.01 and abs(pos[1] - b.y) < 0.01 and abs(pos[2] - b.z) < 0.01, b.name  # still on its board
    for p in mf.plan_parts():
        pos = data.xpos[model.body(f"brick_{p.index}_b").id]
        assert abs(pos[2] - p.pos[2]) < 0.002 and math.dist(pos[:2], p.pos[:2]) < 0.005  # resting on the box floor


def test_box_mass_is_close_to_a_real_eurobox():
    model = mujoco.MjSpec()
    eb.attach_eurobox(model, "box", (0, 0, 0))
    m = model.compile()
    assert 1.5 < m.body_mass[m.body("box_b").id] < 2.3  # a real 64/17 weighs ~1.9 kg


def test_robotino_fits_the_aisle_and_the_arena_runs_without_bricks():
    from sml_env.robots import Robotino3, attach_robotino

    s = mf.build_spec(bricks=False)
    attach_robotino(s, prefix="r_")
    model = s.compile()
    data = mujoco.MjData(model)
    robot = Robotino3(model, "r_")
    robot.set_pose(data, 1.5, 8.0, -math.pi / 2)  # in the aisle in front of duplo_1, facing the shelf
    for _ in range(200):
        robot.drive(data, 0.0, 0.0, 0.0)
        mujoco.mj_step(model, data)
    x, y, _ = robot.pose(data)
    assert math.dist((x, y), (1.5, 8.0)) < 0.05
