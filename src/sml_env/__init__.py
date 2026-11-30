"""Material Flow arena environments for robotenv: ``sml/duplo_build`` (Duplo shelves, Euroboxes, Duplo Build).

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


def make_cfg(name: str = "duplo_build", *, product: int = 34, robot=None, mount=None, num_envs: int = 1, seed: int = 0, **params):
    """A ready ``BaseEnvConfig`` for ``sml/<name>`` in the Material Flow arena. ``robot`` defaults to a 3-link arm standing at the
    front edge of the Duplo Build table (arena coordinates: origin at the bottom-left corner of the plan); pass any robotenv robot
    (and a ``Mount`` / ``MobileMount``) to use another."""
    from robotenv.config import BaseEnvConfig, Chain, Mount

    from . import material_flow as mf

    p = SmlParams(name=name, product=product, **params)
    if robot is None:
        robot = Chain(n=3, axes="zyy", total_length=0.9, total_mass=3.0)
        b = mf.build_station()
        mount = mount or Mount(offset=Pose(pos=(b.plate[0], b.y1 + 0.25, mf.TABLE_TOP), quat=(1, 0, 0, 0)))
    return BaseEnvConfig().robot(robot).task(p, **({"mount": mount} if mount is not None else {})).sim(num_envs=num_envs, seed=seed, scene="empty")
