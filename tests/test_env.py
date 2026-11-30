"""The Duplo build task inside robotenv's MuJoCo environment (needs the ``env`` extra)."""

import pytest
import torch

pytest.importorskip("mujoco")
import sml_env  # noqa: E402
from sml_env import make_cfg, material_flow as mf, spec  # noqa: E402


def _step(env, td):
    td = td.clone()
    td.set("action", torch.zeros(env.action_spec.shape))
    return env.step(td)["next"]


def _task(env):
    return env._task if hasattr(env, "_task") else next(v for v in vars(env).values() if v.__class__.__name__ == "SmlTask")


def _place(env, task, bricks):
    """Put brick i at pos (world, upright) in every env: ``{index: (x, y, z)}``."""
    mask = torch.ones(env._sim.num_envs, dtype=torch.bool)
    for i, p in bricks.items():
        vals = torch.tensor([*p, 1, 0, 0, 0], dtype=torch.float64).repeat(env._sim.num_envs, 1)
        env._sim.write_qpos(task._brick_adr[i], vals, mask)


def _brick(task, material, k=0):
    return [p.index for p in task.parts if p.material == material][k]


def _stack(task, *materials):
    """Positions that seat one brick of each material on the baseplate, bottom first (every brick a different one)."""
    px, py = mf.build_station().plate
    return {_brick(task, m, materials[:i].count(m)): (px, py, task.base_z + i * spec.DUPLO_H) for i, m in enumerate(materials)}


@pytest.mark.parametrize("product", sorted(spec.PRODUCTS))
def test_builds_resets_and_starts_unsolved(product):
    env = make_cfg(product=product, num_envs=2).build()
    td = env.reset()
    nb = td["task", "brick_pos"].shape[1]
    assert nb == len(mf.plan_parts()) > 0 and td["task", "brick_quat"].shape == (2, nb, 4)
    nxt = _step(env, td)
    assert not nxt["success"].any() and nxt["task", "progress"].max() == 0


def test_same_seed_same_scene():
    a = make_cfg(num_envs=2, seed=3).build().reset()["task", "brick_pos"]
    b = make_cfg(num_envs=2, seed=3).build().reset()["task", "brick_pos"]
    c = make_cfg(num_envs=2, seed=4).build().reset()["task", "brick_pos"]
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_battery_solved_by_seating_blue_under_yellow():
    env = make_cfg(product=34).build()
    td = env.reset()
    task = _task(env)
    _place(env, task, _stack(task, 3, 4))
    nxt = _step(env, td)
    assert nxt["success"].all() and nxt["task", "progress"].min() == 1.0


def test_progress_counts_the_seated_bricks():
    env = make_cfg(product=442).build()  # yellow, yellow, green
    td = env.reset()
    task = _task(env)
    _place(env, task, _stack(task, 4, 4))
    nxt = _step(env, td)
    assert float(nxt["task", "progress"].max()) == pytest.approx(2 / 3, abs=1e-5) and not nxt["success"].any()


def test_hammer_has_two_bricks_in_its_top_layer():
    env = make_cfg(product=711).build()
    td = env.reset()
    task = _task(env)
    px, py = mf.build_station().plate
    z = task.base_z
    pos = {_brick(task, 7): (px, py, z), _brick(task, 1, 0): (px - spec.LAYER_DX, py, z + spec.DUPLO_H),
           _brick(task, 1, 1): (px + spec.LAYER_DX, py, z + spec.DUPLO_H)}
    _place(env, task, pos)
    assert _step(env, td)["success"].all()
    pos[_brick(task, 1, 1)] = (px, py, z + spec.DUPLO_H)  # both on the centre line: one of them is wrong
    _place(env, task, pos)
    assert not _step(env, td)["success"].any()


def test_bricks_not_on_the_baseplate_do_not_count():
    env = make_cfg(product=34).build()
    td = env.reset()
    task = _task(env)
    px, py = mf.build_station().plate
    pos = _stack(task, 3, 4)
    pos = {i: (x + 0.5, y, z) for i, (x, y, z) in pos.items()}  # seated on each other, but beside the plate
    _place(env, task, pos)
    assert _step(env, td)["task", "progress"].max() == 0


def test_brick_on_stud_tops_is_not_assembled():
    """A brick resting on the stud tops (4 mm above seated) is stacked but not seated: the task must not call it assembled."""
    env = make_cfg(product=34, brick_jitter=0.0).build()
    td = env.reset()
    task = _task(env)
    pos = _stack(task, 3, 4)
    top = _brick(task, 4)
    x, y, z = pos[top]
    pos[top] = (x, y, z + 0.0042)
    _place(env, task, pos)
    for _ in range(25):
        td = _step(env, td)
    p = td["task", "brick_pos"][0]
    assert float(p[top, 2] - p[_brick(task, 3), 2]) > spec.DUPLO_H + 0.003  # it really rests on the studs
    assert not td["success"].any()


def test_reset_puts_moved_boxes_and_bricks_back():
    env = make_cfg().build()
    td = env.reset()
    task = _task(env)
    home = td["task", "brick_pos"].clone()
    mask = torch.ones(1, dtype=torch.bool)
    env._sim.write_qpos(task._box_adr[0], torch.tensor([[4.0, 5.0, 0.1, 1, 0, 0, 0]], dtype=torch.float64), mask)
    _place(env, task, {0: (4.0, 5.0, 0.3)})
    td = env.reset()
    assert (td["task", "brick_pos"] - home).abs().max() < 0.005  # back in the boxes (reset jitter is up to 2 mm)


def test_plastic_stack_stays_assembled():
    env = make_cfg(product=34, brick_model="plastic", brick_jitter=0.0).build()
    td = env.reset()
    task = _task(env)
    _place(env, task, _stack(task, 3, 4))
    for _ in range(50):
        td = _step(env, td)
    assert td["task", "progress"].min() == 1.0  # nothing slid off or popped
