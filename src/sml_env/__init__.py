"""RoboCup 2026 Smart Manufacturing League (SML) environments for robotenv: ``sml/warehouse`` and ``sml/workbench``.

``import sml_env`` is enough: the provider is also exposed as the ``robotenv.task_providers`` entry point ``sml``.
"""

from __future__ import annotations

from typing import Any

from robotenv.errors import Problem
from robotenv.robot import Pose

from .params import TASKS, SmlParams

__all__ = ["PROVIDER", "SmlParams", "SmlTasks", "make_cfg", "register"]


class SmlTasks:
    SIMULATORS = frozenset({"mujoco"})

    def task_names(self) -> tuple[str, ...]:
        return TASKS

    def params_class(self, name: str) -> type | None:
        return SmlParams if name in TASKS else None

    def mount_frame(self, params: Any) -> Pose:
        return Pose.identity()  # the arena has no robot slot: robots are placed in arena coordinates (origin = centre)

    def validate(self, cfg: Any, simulator: str) -> list[Problem]:
        if simulator not in self.SIMULATORS:
            return [Problem("sim.simulator", f"task {cfg.task.id!r} runs on {sorted(self.SIMULATORS)}, not on {simulator!r}")]
        return []

    def build(self, cfg: Any, simulator: str) -> Any:
        from .task import SmlTask

        return SmlTask(cfg)


PROVIDER = SmlTasks()


def register() -> None:
    from robotenv.config import register_task_provider

    register_task_provider("sml", PROVIDER, replace=True)


def make_cfg(name: str = "workbench", *, stage: str = "entry", scenario: str = "production", side: str = "a", robot=None,
             mount=None, num_envs: int = 1, seed: int = 0, level: str = "human", seconds: float | None = None, **params):
    """A ready ``BaseEnvConfig`` for ``sml/<name>``. ``robot`` defaults to a 3-link arm standing at the front of ``workbench_1``;
    pass any robotenv robot (and a ``Mount`` / ``MobileMount`` in arena coordinates) to use another. ``seconds`` caps the
    episode (default: the tier's time limit from Table 2 of the rules)."""
    from robotenv.config import BaseEnvConfig, Chain, Mount

    from . import spec

    p = SmlParams(name=name, stage=stage, scenario=scenario, side=side, level=level, **params)
    if robot is None:
        robot = Chain(n=3, axes="zyy", total_length=0.9, total_mass=3.0)
        wb = next(s for s in spec.arena_layout() if s.name == f"side_{side}_workbench_1")
        mount = mount or Mount(offset=Pose(pos=(wb.x, wb.y - 0.45, spec.LEVELS[level]), quat=(1, 0, 0, 0)))
    cfg = BaseEnvConfig().robot(robot).task(p, **({"mount": mount} if mount is not None else {})).sim(num_envs=num_envs, seed=seed, scene="empty")
    return cfg
