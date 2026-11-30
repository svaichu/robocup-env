"""SML (RoboCup Smart Manufacturing League) 2026 rules as plain data. No third-party imports.

Source: "Embodied Autonomous Intelligence Workshop V2.0" (15 Apr 2026) and the robocup-sml GitHub org
(``sml_messages``, ``eai_task_server``). Numbers marked PLACEHOLDER are read off figures only and need checking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# --- objects (Fig. 7, 10) ----------------------------------------------------------------------

DUPLO_H = 0.0192  # m, layer pitch (studs sit inside the brick above)
DUPLO_W = 0.0318  # m
DUPLO_L2 = 0.0318  # m, 2x2 brick length (hollow outer size, stud pitch 16 mm; see bricks.py)
DUPLO_L4 = 0.0638  # m, 4x2 brick length

COLORS = {1: "red", 2: "green", 3: "blue", 4: "yellow"}
RGBA = {"red": (0.85, 0.1, 0.1, 1), "green": (0.1, 0.55, 0.2, 1), "blue": (0.1, 0.35, 0.85, 1), "yellow": (0.95, 0.78, 0.1, 1)}


def brick_size(material_id: int) -> tuple[float, float, float]:
    """Full (x, y, z) size of raw material 1..8 (1-4 are 2x2, 5-8 are 2x4)."""
    if not 1 <= material_id <= 8:
        raise ValueError(f"raw material ids are 1..8, got {material_id}")
    return (DUPLO_L2 if material_id <= 4 else DUPLO_L4, DUPLO_W, DUPLO_H)


def brick_color(material_id: int) -> str:
    return COLORS[(material_id - 1) % 4 + 1]


# product id -> layers bottom-to-top; each layer is a tuple of raw material ids (Fig. 7, 10). Beginner-tier products.
PRODUCTS: dict[int, tuple[str, tuple[tuple[int, ...], ...]]] = {
    34: ("battery", ((3,), (4,))),
    13: ("magnet", ((1,), (3,))),
    81: ("e-stop", ((8,), (1,))),
    442: ("carrot", ((4,), (4,), (2,))),
    241: ("traffic_light", ((2,), (4,), (1,))),
    462: ("small_tree", ((4,), (6,), (2,))),
    711: ("hammer", ((7,), (1, 1))),
}


def product_bricks(product_id: int) -> list[tuple[int, int]]:
    """``[(raw material id, layer)]`` of a product, bottom to top."""
    if product_id not in PRODUCTS:
        raise ValueError(f"unknown product {product_id}; known: {sorted(PRODUCTS)}")
    return [(m, k) for k, layer in enumerate(PRODUCTS[product_id][1]) for m in layer]


def expand_material(material_id: int) -> list[int]:
    """One brick per raw id (1..8); a batch id (10..80) is five bricks of that raw id; 90 is a mixed batch."""
    if 1 <= material_id <= 8:
        return [material_id]
    if material_id == 90:
        return [1, 2, 3, 4, 5]
    if material_id % 10 == 0 and 1 <= material_id // 10 <= 8:
        return [material_id // 10] * 5
    if material_id in PRODUCTS:  # a returned product, spawned as its bricks
        return [m for m, _ in product_bricks(material_id)]
    raise ValueError(f"unknown material id {material_id}")


# --- task messages (mirror robocup-sml/sml_messages) ---------------------------------------------

OT_PRODUCE, OT_RECYCLE = 1, 2
ST_STORAGE, ST_WORKBENCH, ST_CUSTOMER, ST_HYBRID = 1, 2, 3, 4


@dataclass(frozen=True)
class Order:
    order_type: int
    product_id: int

    def __post_init__(self):
        if self.order_type not in (OT_PRODUCE, OT_RECYCLE):
            raise ValueError(f"order_type must be 1 or 2, got {self.order_type}")
        if self.product_id not in PRODUCTS:
            raise ValueError(f"unknown product {self.product_id}")


@dataclass(frozen=True)
class Station:
    name: str
    station_type: int
    station_id: int
    material_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class Task:
    order_list: tuple[Order, ...]
    arena_layout: tuple[Station, ...]


# --- arena (Fig. 12, 13; eai_task_server layout). PLACEHOLDER positions, metres, origin at the arena centre ----

ARENA_X, ARENA_Y = 10.0, 7.5
SHELF = (0.90, 0.40)  # m, footprint (Sec. 7.1: 40 x 90 cm shelving)
WALL_100, WALL_50, WALL_H = 1.0, 0.5, 0.40
LEVELS = {"ground": 0.05, "human": 0.75}  # m, top of the operating surface (two operating heights, Fig. 6)

# station name -> (type, x, y, yaw) for side A; side B mirrors x -> -x. Ids: A = 1..7, B = 8..14.
_SIDE_A = (
    ("storage_1", ST_STORAGE, -3.9, -3.3, 0.0),
    ("storage_2", ST_STORAGE, -3.0, -3.3, 0.0),
    ("storage_3", ST_STORAGE, -2.1, -0.8, math.pi / 2),
    ("workbench_1", ST_WORKBENCH, -3.0, 3.0, 0.0),
    ("workbench_2", ST_WORKBENCH, -4.5, 0.2, math.pi / 2),
    ("hybrid_1", ST_HYBRID, -4.6, -1.6, math.pi / 2),
    ("customer_1", ST_CUSTOMER, -1.0, 3.3, 0.0),
)
START_BOX = (1.2, 1.2)  # m
START_A = (-1.2, -2.8)


@dataclass(frozen=True)
class Slot:
    name: str  # "side_a_storage_1"
    station_type: int
    station_id: int
    x: float
    y: float
    yaw: float


def arena_layout() -> tuple[Slot, ...]:
    out = []
    for side, sign, base in (("a", 1, 0), ("b", -1, len(_SIDE_A))):
        for i, (n, t, x, y, yaw) in enumerate(_SIDE_A):
            out.append(Slot(f"side_{side}_{n}", t, base + i + 1, sign * x, y, yaw if sign > 0 else math.pi - yaw))
    return tuple(out)


# --- tiers (Table 2): minutes, orders, returns, fleet ------------------------------------------------

TIERS = {
    ("entry", "production"): 5, ("entry", "lifecycle"): 10,
    ("entry", "recycling"): 5,  # not in Table 2, but eai_task_server has it: 5 min is an assumption
    ("beginner", "production"): 5, ("beginner", "recycling"): 5, ("beginner", "lifecycle"): 10,
    ("advanced", "production"): 10, ("advanced", "recycling"): 10, ("advanced", "lifecycle"): 15,
}  # time limit, minutes


def time_limit_s(stage: str, scenario: str) -> float:
    return 60.0 * TIERS[(stage, scenario)]


# --- test tasks: copied from robocup-sml/eai_task_server (hardcoded there; no guarantee they match competition) ----

_P, _R = OT_PRODUCE, OT_RECYCLE
# (stage, scenario) -> (orders, {station: material_ids} for side A)
SCENARIOS: dict[tuple[str, str], tuple[tuple[Order, ...], dict[str, tuple[int, ...]]]] = {
    ("entry", "production"): ((Order(_P, 13),), {"storage_1": (1,), "storage_2": (3,)}),
    ("entry", "recycling"): ((Order(_R, 34),), {"storage_1": (4,), "storage_2": (3,), "customer_1": (34,)}),
    ("entry", "lifecycle"): (
        (Order(_P, 34), Order(_P, 81), Order(_R, 13)),
        {"storage_1": (1, 8), "storage_2": (3, 4), "customer_1": (13,)},
    ),
    ("beginner", "production"): (
        (Order(_P, 81), Order(_P, 442)), {"storage_1": (2, 1), "storage_2": (8,), "storage_3": (40,)},
    ),
    ("beginner", "recycling"): (
        (Order(_R, 13), Order(_R, 241)), {"storage_1": (1, 3), "storage_3": (4,), "hybrid_1": (2,)},
    ),
    ("beginner", "lifecycle"): (
        (Order(_P, 13), Order(_P, 462), Order(_P, 711), Order(_R, 442), Order(_R, 34)),
        {"storage_1": (10, 2), "storage_2": (4, 30), "storage_3": (6,), "hybrid_1": (7,), "customer_1": (34, 442)},
    ),
}


def scenario_task(stage: str, scenario: str, side: str = "a") -> Task:
    """The ``Task`` message of a built-in scenario (both sides get the same stations, as in the task server)."""
    if (stage, scenario) not in SCENARIOS:
        raise ValueError(f"no built-in scenario {stage}/{scenario}; known: {sorted(SCENARIOS)}")
    orders, mats = SCENARIOS[(stage, scenario)]
    layout = tuple(
        Station(s.name, s.station_type, s.station_id, mats.get(s.name.split("_", 2)[2], ()))
        for s in arena_layout() if s.name.startswith(f"side_{side}_")
    )
    return Task(orders, layout)
