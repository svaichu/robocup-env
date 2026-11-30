"""The Material Flow arena (14 x 10 m, 1 m grid) as plain data plus a builder for a ``mujoco.MjSpec``.

v1 covers two parts of the plan only: the three **Duplo shelves** (Euroboxes full of Duplo bricks) and the **Duplo Build** station.
The rest of the plan (SMD, PCB, P&P, soldering, doors, gates, chargers, inner walls) is not built yet.

Coordinates are the plan's: origin at the bottom-left corner, x right (0..14), y up (0..10), metres; cell ``(col, row)`` is the
square ``[col, col + 1] x [row, row + 1]``. Pure Python except inside ``build_spec``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import bricks as brick_models, eurobox as eb, spec

ARENA_X, ARENA_Y = 14.0, 10.0  # m
CELL = 1.0  # m
WALL_T, WALL_H = 0.10, 0.60  # m, perimeter wall (PLACEHOLDER)
FACING = {"E": 0.0, "N": math.pi / 2, "W": math.pi, "S": -math.pi / 2}  # direction a shelf opens towards -> yaw of its frame

# --- shelf: a 1 m bay with three tiers, two Euroboxes per tier (short side towards the robot, hand-holds facing it) ----------
SHELF_W, SHELF_D = 0.96, 0.66  # m, footprint of one bay (width along the wall, depth into the cell)
TIERS = (0.10, 0.40, 0.70)  # m, top of each board above the floor
BOARD_T, POST, RAIL_T = 0.02, 0.04, 0.02  # m
SHELF_H = 0.82  # m, top of the posts
SLOT_Y = (-0.21, 0.21)  # m, box centres across the bay (local y); the long side of a box runs front to back (local x)
BOX_X = -SHELF_D / 2 + RAIL_T + eb.LENGTH / 2 + 0.005  # box centre, pushed against the rear rail

# --- Duplo Build: a table against the south wall, 2 x 2 cells of floor in front of it ---------------------------------------
TABLE_TOP = 0.75  # m, working height of the table
TABLE_T, LEG = 0.04, 0.05  # m
TABLE_DEPTH = 0.90  # m
PLATE = 24 * brick_models.STUD_PITCH  # 0.384 m, the big Duplo baseplate (24 x 24 studs)
PLATE_T = 0.006  # m


@dataclass(frozen=True)
class Fill:
    """What a box holds: ``count`` bricks of raw material ``material`` (1-4 are 2x2 bricks, 5-8 are 4x2, colours as in ``spec``)."""

    material: int
    count: int


@dataclass(frozen=True)
class Shelf:
    name: str
    cell: tuple[int, int]  # (col, row) of the plan cell the bay stands in
    facing: str  # "N", "E", "S" or "W": the side the robot works from
    boxes: tuple[tuple[Fill | None, Fill | None], ...]  # per tier (bottom first), per slot (SLOT_Y order); None = empty box

    def pose(self) -> tuple[float, float, float]:
        """x, y, yaw of the bay frame: origin at the bay centre, +x towards the open side. The bay is pushed to the cell's rear edge."""
        yaw = FACING[self.facing]
        c, s = math.cos(yaw), math.sin(yaw)
        push = CELL / 2 - SHELF_D / 2  # from the cell centre towards the rear
        return self.cell[0] + 0.5 - c * push, self.cell[1] + 0.5 - s * push, yaw


# The three "Duplo" cells of the plan. Two colours of 2x2 / 4x2 bricks per shelf, the top tier left empty on purpose (spare / returns).
# Counts are small because each hollow, studded brick costs ~0.14 ms per physics step; raise them in ``SHELVES`` if you can afford it.
SHELVES: tuple[Shelf, ...] = (
    Shelf("duplo_1", (1, 9), "S", ((Fill(1, 4), Fill(2, 4)), (Fill(3, 4), Fill(4, 4)), (None, None))),
    Shelf("duplo_2", (2, 9), "S", ((Fill(5, 3), Fill(6, 3)), (Fill(7, 3), Fill(8, 3)), (None, None))),
    Shelf("duplo_3", (1, 3), "S", ((Fill(1, 3), Fill(3, 3)), (Fill(5, 2), Fill(7, 2)), (None, None))),
)

BUILD_CELLS = ((7, 0), (8, 0), (7, 1), (8, 1))  # the four "Duplo Build" cells: x 7..9, y 0..2


@dataclass(frozen=True)
class Placed:
    """A box in arena coordinates: ``x, y`` the centre of its underside, ``z`` the height of the underside."""

    name: str
    x: float
    y: float
    z: float
    yaw: float  # long side direction
    fill: Fill | None = None


@dataclass(frozen=True)
class Part:
    """A brick at its start position in arena coordinates (centre of the brick)."""

    index: int
    material: int
    box: str
    pos: tuple[float, float, float]
    yaw: float


@dataclass(frozen=True)
class Build:
    """Duplo Build: table (x range, y range), the plate centre, and the two boxes (parts in, product out)."""

    x0: float
    x1: float
    y0: float
    y1: float
    plate: tuple[float, float]  # xy of the baseplate centre
    boxes: tuple[Placed, ...]


def build_station() -> Build:
    """Table 2 m x 0.9 m on the south wall; parts box, baseplate and product box in a row, equal gaps."""
    x0 = min(c for c, _ in BUILD_CELLS)
    x1 = max(c for c, _ in BUILD_CELLS) + CELL
    y0, y1 = 0.0, TABLE_DEPTH
    gap = (x1 - x0 - 2 * eb.LENGTH - PLATE) / 4
    xin = x0 + gap + eb.LENGTH / 2
    xplate = xin + eb.LENGTH / 2 + gap + PLATE / 2
    xout = xplate + PLATE / 2 + gap + eb.LENGTH / 2
    yc = (y0 + y1) / 2
    return Build(x0, x1, y0, y1, (xplate, yc), (Placed("build_in", xin, yc, TABLE_TOP, 0.0), Placed("build_out", xout, yc, TABLE_TOP, 0.0)))


def shelf_boxes(shelf: Shelf) -> list[Placed]:
    x, y, yaw = shelf.pose()
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for t, (z, pair) in enumerate(zip(TIERS, shelf.boxes)):
        for k, (ly, fill) in enumerate(zip(SLOT_Y, pair)):
            out.append(Placed(f"{shelf.name}_t{t}_{k}", x + c * BOX_X - s * ly, y + s * BOX_X + c * ly, z, yaw, fill))
    return out


def _grid(material: int, count: int, box: eb.Eurobox = eb.Eurobox()) -> list[tuple[float, float]]:
    """Positions on the box floor (box frame) for ``count`` bricks of one kind, row by row, aligned with the box."""
    big = material > 4
    size = (brick_models.STUD_PITCH * 4, brick_models.STUD_PITCH * 2) if big else (brick_models.STUD_PITCH * 2,) * 2
    pitch = (size[0] + 0.012, size[1] + 0.012)
    ix, iy = box.inner
    cols, rows = int((ix - 0.04) // pitch[0]), int((iy - 0.04) // pitch[1])
    if count > cols * rows:
        raise ValueError(f"{count} bricks of material {material} do not fit in a box ({cols * rows})")
    return [((k % cols - (cols - 1) / 2) * pitch[0], (k // cols - (rows - 1) / 2) * pitch[1]) for k in range(count)]


def plan_parts() -> list[Part]:
    """Every brick, in the order the shelves are listed; indices are the ``brick_<i>`` names in the spec."""
    parts: list[Part] = []
    for shelf in SHELVES:
        for box in shelf_boxes(shelf):
            if box.fill is None:
                continue
            c, s = math.cos(box.yaw), math.sin(box.yaw)
            z = box.z + eb.FLOOR + brick_models.HALF_H + 0.0003
            for lx, ly in _grid(box.fill.material, box.fill.count):
                parts.append(Part(len(parts), box.fill.material, box.name, (box.x + c * lx - s * ly, box.y + s * lx + c * ly, z), box.yaw))
    return parts


def all_boxes() -> list[Placed]:
    return [b for sh in SHELVES for b in shelf_boxes(sh)] + list(build_station().boxes)


def cell_of(x: float, y: float) -> tuple[int, int]:
    return int(x // CELL), int(y // CELL)


# --- MuJoCo --------------------------------------------------------------------------------------------------------------


def _quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]


def build_spec(*, bricks: bool = True, brick_model: str = "loose"):
    """A new ``mujoco.MjSpec`` holding the arena (see ``attach_arena``), lit so that a render is readable."""
    import mujoco

    s = mujoco.MjSpec()
    s.visual.headlight.ambient, s.visual.headlight.diffuse = [0.5, 0.5, 0.5], [0.6, 0.6, 0.6]
    attach_arena(s, bricks=bricks, brick_model=brick_model)
    return s


def attach_arena(s, *, bricks: bool = True, brick_model: str = "loose") -> None:
    """Add floor, perimeter walls, the Duplo shelves with their Euroboxes and bricks, and Duplo Build to ``s`` (a ``mujoco.MjSpec``).

    Static geoms use contype 0 / conaffinity 1 (they collide with robots, boxes and bricks, not with each other).
    Boxes are bodies ``<shelf>_t<tier>_<slot>_b`` / ``build_in_b`` / ``build_out_b``; bricks are ``brick_<i>_b`` (see ``plan_parts``)."""
    import mujoco

    wb = s.worldbody
    box = mujoco.mjtGeom.mjGEOM_BOX
    cyl = mujoco.mjtGeom.mjGEOM_CYLINDER

    def static(name, size, pos, rgba, yaw=0.0, kind=box):
        wb.add_geom(name=name, type=kind, size=size, pos=list(pos), quat=_quat(yaw), contype=0, conaffinity=1, rgba=list(rgba))

    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[ARENA_X, ARENA_Y, 0.1], pos=[ARENA_X / 2, ARENA_Y / 2, 0],
                contype=0, conaffinity=1, rgba=[0.80, 0.81, 0.83, 1])
    wb.add_light(name="light", pos=[ARENA_X / 2, ARENA_Y / 2, 8], dir=[0, 0, -1])
    for name, pos, half in (("wall_n", (ARENA_X / 2, ARENA_Y + WALL_T / 2), (ARENA_X / 2 + WALL_T, WALL_T / 2)),
                            ("wall_s", (ARENA_X / 2, -WALL_T / 2), (ARENA_X / 2 + WALL_T, WALL_T / 2)),
                            ("wall_e", (ARENA_X + WALL_T / 2, ARENA_Y / 2), (WALL_T / 2, ARENA_Y / 2)),
                            ("wall_w", (-WALL_T / 2, ARENA_Y / 2), (WALL_T / 2, ARENA_Y / 2))):
        static(name, [half[0], half[1], WALL_H / 2], (*pos, WALL_H / 2), (0.23, 0.24, 0.27, 1))

    # floor marking of the build zone (visual only)
    bx0, bx1 = min(c for c, _ in BUILD_CELLS), max(c for c, _ in BUILD_CELLS) + CELL
    by0, by1 = min(r for _, r in BUILD_CELLS), max(r for _, r in BUILD_CELLS) + CELL
    wb.add_geom(name="build_zone", type=box, size=[(bx1 - bx0) / 2, (by1 - by0) / 2, 0.0005], pos=[(bx0 + bx1) / 2, (by0 + by1) / 2, 0.0005],
                contype=0, conaffinity=0, rgba=[0.85, 0.35, 0.32, 1])

    # shelves
    wood, steel = (0.72, 0.60, 0.42, 1), (0.50, 0.52, 0.55, 1)
    for sh in SHELVES:
        x, y, yaw = sh.pose()
        c, sn = math.cos(yaw), math.sin(yaw)

        def put(name, half, lx, ly, z, rgba, sh=sh, x=x, y=y, c=c, sn=sn, yaw=yaw):
            static(f"{sh.name}_{name}", half, (x + c * lx - sn * ly, y + sn * lx + c * ly, z), rgba, yaw)

        for i, (px, py) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            put(f"post{i}", [POST / 2, POST / 2, SHELF_H / 2], px * (SHELF_D / 2 - POST / 2), py * (SHELF_W / 2 - POST / 2), SHELF_H / 2, steel)
        for t, top in enumerate(TIERS):
            put(f"board{t}", [SHELF_D / 2, SHELF_W / 2, BOARD_T / 2], 0, 0, top - BOARD_T / 2, wood)
            put(f"rail{t}", [RAIL_T / 2, (SHELF_W - 2 * POST) / 2, 0.02], -SHELF_D / 2 + RAIL_T / 2, 0, top + 0.02, steel)

    # Duplo Build: table, baseplate with studs
    b = build_station()
    tw, td = b.x1 - b.x0, b.y1 - b.y0
    static("build_top", [tw / 2, td / 2, TABLE_T / 2], ((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, TABLE_TOP - TABLE_T / 2), (0.62, 0.64, 0.66, 1))
    for i, (px, py) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        static(f"build_leg{i}", [LEG / 2, LEG / 2, (TABLE_TOP - TABLE_T) / 2],
               (b.x0 + LEG / 2 + px * (tw - LEG), b.y0 + LEG / 2 + py * (td - LEG), (TABLE_TOP - TABLE_T) / 2), (0.35, 0.36, 0.40, 1))
    px, py = b.plate
    static("build_plate", [PLATE / 2, PLATE / 2, PLATE_T / 2], (px, py, TABLE_TOP + PLATE_T / 2), (0.2, 0.55, 0.3, 1))
    n = 24
    for i in range(n):
        for j in range(n):
            static(f"build_stud_{i}_{j}", [brick_models.STUD_R, brick_models.STUD_HH, 0],
                   (px + (i - (n - 1) / 2) * brick_models.STUD_PITCH, py + (j - (n - 1) / 2) * brick_models.STUD_PITCH,
                    TABLE_TOP + PLATE_T + brick_models.STUD_HH), (0.2, 0.55, 0.3, 1), kind=cyl)

    for pb in all_boxes():
        eb.attach_eurobox(s, pb.name, (pb.x, pb.y, pb.z), pb.yaw)
    if bricks:
        for p in plan_parts():
            brick_models.attach_brick(s, p.index, "brick_2x2" if p.material <= 4 else "brick_4x2",
                                      spec.RGBA[spec.brick_color(p.material)], p.pos, _quat(p.yaw), brick_model)
