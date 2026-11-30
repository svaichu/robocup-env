"""Config side of the ``sml`` task provider (numpy/torch free): which task runs in the Material Flow arena."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, ClassVar, Mapping

from robotenv.errors import ConfigError

from . import spec

TASKS = ("duplo_build",)


@dataclass(frozen=True)
class SmlParams:
    """``sml/duplo_build``: take bricks out of the Euroboxes on the Duplo shelves and assemble ``product`` on the baseplate of Duplo Build.

    ``product`` is a key of ``spec.PRODUCTS`` (the shelves hold every brick 1..8); ``brick_jitter`` (m) is the uniform xy noise
    on brick placement in the boxes at reset (at most 4 mm, so neighbouring bricks cannot overlap); ``brick_model`` is the
    contact model of the hollow Duplo bricks, ``"loose"`` (rigid, friction) or ``"plastic"`` (clutch fit; needs dt 0.5 ms, see
    ``bricks.py``).
    """

    provider: ClassVar[str] = "sml"
    uses_goal: ClassVar[bool] = False  # the product defines success; no target region

    name: str = "duplo_build"
    product: int = 34
    brick_jitter: float = 0.002
    brick_model: str = "loose"
    reset_noise: float = 0.0  # rad on the robot's initial joints (read by the environment)
    terminate_on_success: bool = True  # read by the environment

    def __post_init__(self):
        if self.name not in TASKS:
            raise ConfigError("name", f"must be one of {list(TASKS)}, got {self.name!r}")
        if self.product not in spec.PRODUCTS:
            raise ConfigError("product", f"must be one of {sorted(spec.PRODUCTS)}, got {self.product!r}")
        if self.brick_model not in ("loose", "plastic"):
            raise ConfigError("brick_model", f"must be one of ['loose', 'plastic'], got {self.brick_model!r}")
        if not 0 <= self.brick_jitter <= 0.004:
            raise ConfigError("brick_jitter", "must be in [0, 0.004]")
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
