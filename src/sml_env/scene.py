"""The SML arena as geometry: a pure-Python brick plan plus a function that adds everything to a ``mujoco.MjSpec``."""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import spec

COLS, SPACING = 11, (0.08, 0.05)  # slot grid on a station surface: columns along the shelf, (dx, dy) spacing
HALF_X, HALF_Y = spec.SHELF[0] / 2, spec.SHELF[1] / 2


@dataclass(frozen=True)
class Brick:
    index: int
    material: int  # raw material id 1..8
    station: str  # station the brick starts on, e.g. "side_a_storage_1"
    order: int | None  # index of the order this brick belongs to (workbench task), else None
    layer: int  # 0 = bottom of its product; loose bricks are layer 0
    group: int  # index of the brick this one is stacked with (itself when loose or at the bottom)
    local: tuple[float, float, float]  # x, y, z on the station surface (z above the surface, brick centre)


def station_xy(slot: spec.Slot, lx: float, ly: float) -> tuple[float, float]:
    c, s = math.cos(slot.yaw), math.sin(slot.yaw)
    return slot.x + c * lx - s * ly, slot.y + s * lx + c * ly


def _slot(k: int) -> tuple[float, float]:
    return (k % COLS - COLS // 2) * SPACING[0], (k // COLS - 3) * SPACING[1]


def _stack(index: int, product_id: int, order: int | None, station: str, origin: tuple[float, float]) -> list[Brick]:
    """An assembled product: layer k sits at z = (k + 0.5) * brick height; two bricks in a layer are 1.6 cm either side."""
    bricks, base = [], index
    for i, (m, layer) in enumerate(spec.product_bricks(product_id)):
        n_layer = len(spec.PRODUCTS[product_id][1][layer])
        pos_in_layer = [b for b in spec.product_bricks(product_id)[: i + 1] if b[1] == layer]
        dx = 0.0 if n_layer == 1 else (-0.016 if len(pos_in_layer) == 1 else 0.016)
        bricks.append(Brick(index + i, m, station, order, layer, base, (origin[0] + dx, origin[1], (layer + 0.5) * spec.DUPLO_H)))
    return bricks


def plan_bricks(params) -> tuple[spec.Task, list[Brick]]:
    """The scenario's ``Task`` and where every brick starts (stations are those of ``params.side``).

    warehouse: storage / hybrid stations hold their ``material_ids``; the customer counter holds returned products, assembled.
    workbench: ``workbench_1`` holds, per order, the loose raw bricks of a PRODUCE order or the assembled product of a RECYCLE order.
    """
    task = spec.scenario_task(params.stage, params.scenario, params.side)
    bricks: list[Brick] = []
    if params.name == "warehouse":
        for st in task.arena_layout:
            k = 0  # next free slot on this station
            for mid in st.material_ids:
                if mid in spec.PRODUCTS:
                    bricks += _stack(len(bricks), mid, None, st.name, _slot(k))
                    k += 1
                else:
                    for raw in spec.expand_material(mid):
                        x, y = _slot(k)
                        bricks.append(Brick(len(bricks), raw, st.name, None, 0, len(bricks), (x, y, spec.DUPLO_H / 2)))
                        k += 1
    else:  # workbench
        wb = f"side_{params.side}_workbench_1"
        k = 0
        for oi, order in enumerate(task.order_list):
            if order.order_type == spec.OT_RECYCLE:
                bricks += _stack(len(bricks), order.product_id, oi, wb, (_slot(k)[0], _slot(k)[1]))
                k += 1
            else:
                for raw, layer in spec.product_bricks(order.product_id):
                    x, y = _slot(k)
                    bricks.append(Brick(len(bricks), raw, wb, oi, layer, len(bricks), (x, y, spec.DUPLO_H / 2)))
                    k += 1
    return task, bricks


def attach_arena(spec_, params, bricks: list[Brick]) -> None:
    """Add floor, perimeter walls, every station and the bricks to ``spec_`` (a ``mujoco.MjSpec``). Scene geoms collide with
    robot geoms and bricks but not with each other (robotenv's convention)."""
    import mujoco

    top = spec.LEVELS[params.level]
    box = mujoco.mjtGeom.mjGEOM_BOX
    wb = spec_.worldbody

    def quat(yaw):
        return [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[spec.ARENA_X, spec.ARENA_Y, 0.1], contype=0, conaffinity=1,
                rgba=[0.35, 0.35, 0.38, 1])
    wb.add_light(name="light", pos=[0, 0, 5], dir=[0, 0, -1])
    t = 0.05  # wall thickness (PLACEHOLDER: "may vary between events")
    for name, pos, half in (("wall_n", (0, spec.ARENA_Y / 2 + t / 2), (spec.ARENA_X / 2 + t, t / 2)),
                            ("wall_s", (0, -spec.ARENA_Y / 2 - t / 2), (spec.ARENA_X / 2 + t, t / 2)),
                            ("wall_e", (spec.ARENA_X / 2 + t / 2, 0), (t / 2, spec.ARENA_Y / 2)),
                            ("wall_w", (-spec.ARENA_X / 2 - t / 2, 0), (t / 2, spec.ARENA_Y / 2))):
        wb.add_geom(name=name, type=box, size=[half[0], half[1], spec.WALL_H / 2], pos=[pos[0], pos[1], spec.WALL_H / 2],
                    contype=0, conaffinity=1, rgba=[0.95, 0.95, 0.95, 1])
    colors = {spec.ST_STORAGE: (0.2, 0.7, 0.3), spec.ST_WORKBENCH: (0.8, 0.5, 0.8), spec.ST_CUSTOMER: (0.95, 0.55, 0.25),
              spec.ST_HYBRID: (0.6, 0.6, 0.6)}
    slots = {s.name: s for s in spec.arena_layout()}
    for s in slots.values():
        wb.add_geom(name=s.name, type=box, size=[HALF_X, HALF_Y, top / 2], pos=[s.x, s.y, top / 2], quat=quat(s.yaw),
                    contype=0, conaffinity=1, rgba=[*colors[s.station_type], 1])
    for b in bricks:
        s = slots[b.station]
        x, y = station_xy(s, b.local[0], b.local[1])
        body = wb.add_body(name=f"brick_{b.index}", pos=[x, y, top + b.local[2]], quat=quat(s.yaw))
        body.add_freejoint(name=f"brick_{b.index}_free")
        size = spec.brick_size(b.material)
        body.add_geom(name=f"brick_{b.index}_geom", type=box, size=[size[0] / 2, size[1] / 2, size[2] / 2], density=300,
                      contype=1, conaffinity=1, rgba=list(spec.RGBA[spec.brick_color(b.material)]), friction=[1.0, 0.01, 0.001])
