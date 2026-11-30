"""The standard Eurobox (modular stacking container, 600 x 400 mm footprint) as a MuJoCo body. Standard library only;
``attach_eurobox`` takes a ``mujoco.MjSpec``.

The footprint is fixed by the standard (600 x 400, with 400 x 300 and 300 x 200 as the half / quarter modules); the height
comes in 120, 170, 220 and 270 mm. The default is the common 64/17 box (600 x 400 x 170). Everything else is a simplification:

* straight 3 mm walls and a 4 mm floor (real boxes taper, have a stacking rim, ribs and feet);
* one hand-hold slot per short wall (120 x 30 mm, 25 mm under the rim), the part a gripper or a hook gets hold of;
* density 900 kg/m^3 (polypropylene), which gives about 1.8 kg for a 64/17 box, close to the real ~1.9 kg.

Body frame: origin at the centre of the footprint on the underside, x along the long side (600), y along the short side (400),
z up. The body has a free joint, so a robot can pull a box out of a shelf.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

LENGTH, WIDTH = 0.600, 0.400  # m, outer footprint (the standard 600 x 400 module)
HEIGHTS = (0.120, 0.170, 0.220, 0.270)  # m, the standard heights
HEIGHT = 0.170  # m, default: 64/17
WALL, FLOOR = 0.003, 0.004  # m
SLOT_W, SLOT_H, SLOT_BELOW_RIM = 0.120, 0.030, 0.025  # m, hand-hold in each short wall
DENSITY = 900.0  # kg/m^3
RGBA = (0.42, 0.50, 0.58, 1.0)


@dataclass(frozen=True)
class Eurobox:
    """Outer size of a Eurobox in metres. ``height`` must be one of the standard heights."""

    height: float = HEIGHT
    length: float = LENGTH
    width: float = WIDTH

    def __post_init__(self):
        if self.height not in HEIGHTS:
            raise ValueError(f"Eurobox heights are {HEIGHTS} m, got {self.height}")
        if (self.length, self.width) not in ((0.6, 0.4), (0.4, 0.3), (0.3, 0.2)):
            raise ValueError(f"Eurobox footprints are 600x400, 400x300 and 300x200 mm, got {self.length}x{self.width}")

    @property
    def inner(self) -> tuple[float, float]:
        """Inner (length, width) at the floor, metres."""
        return self.length - 2 * WALL, self.width - 2 * WALL

    @property
    def floor_top(self) -> float:
        """Height of the inside floor above the underside, metres."""
        return FLOOR


def eurobox_xml(box: Eurobox = Eurobox(), rgba: tuple[float, float, float, float] = RGBA) -> str:
    """A complete MJCF for one box: body ``b`` with free joint ``free`` (see the module docstring for the frame)."""
    root = ET.Element("mujoco")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="b")
    ET.SubElement(body, "freejoint", name="free")
    hl, hw, h = box.length / 2, box.width / 2, box.height

    def part(x0, x1, y0, y1, z0, z1):
        ET.SubElement(body, "geom", type="box", size=" ".join(f"{v:.6g}" for v in ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)),
                      pos=" ".join(f"{v:.6g}" for v in ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)),
                      density=str(DENSITY), rgba=" ".join(map(str, rgba)), friction="0.6 0.005 0.0001")

    part(-hl, hl, -hw, hw, 0, FLOOR)
    for s in (-1, 1):
        part(-hl, hl, min(s * hw, s * (hw - WALL)), max(s * hw, s * (hw - WALL)), FLOOR, h)  # long walls
        x0, x1 = sorted((s * hl, s * (hl - WALL)))  # short wall with a hand-hold, between the long walls
        z1 = h - SLOT_BELOW_RIM
        z0 = z1 - SLOT_H
        part(x0, x1, -hw + WALL, hw - WALL, FLOOR, z0)
        part(x0, x1, -hw + WALL, hw - WALL, z1, h)
        for t in (-1, 1):
            part(x0, x1, min(t * SLOT_W / 2, t * (hw - WALL)), max(t * SLOT_W / 2, t * (hw - WALL)), z0, z1)
    return ET.tostring(root, encoding="unicode")


def attach_eurobox(spec_, name: str, pos, yaw: float = 0.0, box: Eurobox = Eurobox(), rgba=RGBA) -> None:
    """Attach a box to ``spec_`` (a ``mujoco.MjSpec``) as body ``<name>_b`` with joint ``<name>_free``.

    ``pos`` is the centre of the underside; ``yaw`` turns the long side from +x towards +y (radians)."""
    import math

    import mujoco

    child = mujoco.MjSpec.from_string(eurobox_xml(box, tuple(rgba)))
    spec_.attach(child, frame=spec_.worldbody.add_frame(pos=list(pos), quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]),
                 prefix=f"{name}_")
