"""The SML tasks inside robotenv's MuJoCo environment (needs the ``env`` extra)."""

import pytest
import torch

pytest.importorskip("mujoco")
import sml_env  # noqa: E402
from sml_env import make_cfg, spec  # noqa: E402

CASES = [(n, st, sc) for n in ("workbench", "warehouse") for (st, sc) in sorted(spec.SCENARIOS)]


def _step(env, td):
    td = td.clone()
    td.set("action", torch.zeros(env.action_spec.shape))
    return env.step(td)["next"]


@pytest.mark.parametrize("name,stage,scenario", CASES)
def test_builds_resets_and_starts_unsolved(name, stage, scenario):
    env = make_cfg(name, stage=stage, scenario=scenario, num_envs=2).build()
    td = env.reset()
    nb = td["task", "brick_pos"].shape[1]
    assert nb > 0 and td["task", "brick_quat"].shape == (2, nb, 4)
    nxt = _step(env, td)
    assert not nxt["success"].any()
    if name == "workbench":
        assert nxt["task", "progress"].max() == 0  # nothing is assembled / disassembled yet


def test_same_seed_same_scene_and_masked_reset():
    a = make_cfg("workbench", num_envs=2, seed=3).build().reset()["task", "brick_pos"]
    b = make_cfg("workbench", num_envs=2, seed=3).build().reset()["task", "brick_pos"]
    c = make_cfg("workbench", num_envs=2, seed=4).build().reset()["task", "brick_pos"]
    assert torch.equal(a, b) and not torch.equal(a, c)


def _place(env, task, pos):
    """Put brick i at pos[i] (world, upright) in every env."""
    mask = torch.ones(env._sim.num_envs, dtype=torch.bool)
    for i, p in enumerate(pos):
        vals = torch.tensor([*p, 1, 0, 0, 0], dtype=torch.float64).repeat(env._sim.num_envs, 1)
        env._sim.write_qpos(task._adr[i], vals, mask)


def _task(env):
    return env._task if hasattr(env, "_task") else next(v for v in vars(env).values() if v.__class__.__name__ == "SmlTask")


def test_workbench_production_solved_by_stacking():
    env = make_cfg("workbench", stage="entry", scenario="production").build()
    td = env.reset()
    task = _task(env)
    wb = next(s for s in spec.arena_layout() if s.name == "side_a_workbench_1")
    z = task.top + spec.DUPLO_H / 2
    _place(env, task, [(wb.x, wb.y, z), (wb.x, wb.y, z + spec.DUPLO_H)])  # brick 1 (red 2x2) under brick 3 (blue 2x2)
    nxt = _step(env, td)
    assert nxt["success"].all() and nxt["task", "progress"].min() == 1.0


def test_warehouse_delivery_solved_by_moving_bricks_to_workbench():
    env = make_cfg("warehouse", stage="entry", scenario="production").build()
    td = env.reset()
    task = _task(env)
    wb = next(s for s in spec.arena_layout() if s.name == "side_a_workbench_1")
    z = task.top + spec.DUPLO_H / 2
    _place(env, task, [(wb.x - 0.1, wb.y, z), (wb.x + 0.1, wb.y, z)])
    assert _step(env, td)["success"].all()


def test_brick_on_stud_tops_is_not_assembled():
    """A brick resting on the stud tops (4 mm above seated) is stacked but not seated: the task must not call it assembled."""
    env = make_cfg("workbench", stage="entry", scenario="production", brick_jitter=0.0).build()
    td = env.reset()
    task = _task(env)
    wb = next(s for s in spec.arena_layout() if s.name == "side_a_workbench_1")
    z = task.top + spec.DUPLO_H / 2
    _place(env, task, [(wb.x, wb.y, z), (wb.x, wb.y, z + spec.DUPLO_H + 0.0042)])
    for _ in range(25):
        td = _step(env, td)
    pos = td["task", "brick_pos"][0]
    assert float(pos[1, 2] - pos[0, 2]) > spec.DUPLO_H + 0.003  # it really rests on the studs
    assert not td["success"].any()


def test_plastic_stack_stays_assembled():
    env = make_cfg("workbench", stage="beginner", scenario="recycling", brick_model="plastic", brick_jitter=0.0).build()
    td = env.reset()
    p0 = td["task", "brick_pos"].clone()
    for _ in range(50):
        td = _step(env, td)
    assert (td["task", "brick_pos"] - p0).abs().max() < 0.005  # nothing slid or fell
    assert td["task", "progress"].max() == 0  # still stacked: the recycle orders are not done
