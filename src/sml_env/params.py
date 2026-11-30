"""Config side of the ``sml`` task provider (numpy/torch free): which SML task, stage, scenario and arena side."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, ClassVar, Mapping

from robotenv.errors import ConfigError

from . import spec

TASKS = ("warehouse", "workbench")
SCENARIOS = ("production", "recycling", "lifecycle")
STAGES = ("entry", "beginner", "advanced")
SIDES = ("a", "b")


@dataclass(frozen=True)
class SmlParams:
    """``sml/warehouse`` (deliver materials / returned products to a workbench) or ``sml/workbench`` (assemble / disassemble).

    ``stage`` x ``scenario`` picks a built-in order set (see ``spec.SCENARIOS``); ``side`` is the arena side whose bricks are
    spawned (the other side's stations still stand); ``level`` is the operating height of the stations ("human" or "ground");
    ``brick_jitter`` (m) is the uniform xy noise on brick placement at reset; ``brick_model`` is the contact model of the hollow
    Duplo bricks, ``"loose"`` (rigid, friction) or ``"plastic"`` (clutch fit; needs dt 0.5 ms, see ``bricks.py``).
    """

    provider: ClassVar[str] = "sml"
    uses_goal: ClassVar[bool] = False  # the orders define success; no target region

    name: str
    stage: str = "entry"
    scenario: str = "production"
    side: str = "a"
    level: str = "human"
    brick_jitter: float = 0.01
    brick_model: str = "loose"
    reset_noise: float = 0.0  # rad on the robot's initial joints (read by the environment)
    terminate_on_success: bool = True  # read by the environment

    def __post_init__(self):
        for field, value, allowed in (("name", self.name, TASKS), ("stage", self.stage, STAGES), ("scenario", self.scenario, SCENARIOS),
                                      ("side", self.side, SIDES), ("brick_model", self.brick_model, ("loose", "plastic")), ("level", self.level, tuple(spec.LEVELS))):
            if value not in allowed:
                raise ConfigError(field, f"must be one of {list(allowed)}, got {value!r}")
        if (self.stage, self.scenario) not in spec.SCENARIOS:
            raise ConfigError("scenario", f"no built-in scenario {self.stage}/{self.scenario}; known: {sorted(spec.SCENARIOS)}")
        if self.brick_jitter < 0:
            raise ConfigError("brick_jitter", "must be >= 0")
        if self.reset_noise < 0:
            raise ConfigError("reset_noise", "must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SmlParams":
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ConfigError("", f"unknown keys {sorted(unknown)}")
        return cls(**d)
