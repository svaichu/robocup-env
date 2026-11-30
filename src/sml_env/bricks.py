"""Hollow Duplo-style bricks (2x2 and 4x2) as MuJoCo bodies: walls, roof, underside tubes and studs, so bricks stack and can be
grasped like the real workpieces. Imports only the standard library; ``attach_brick`` takes a ``mujoco.MjSpec``.

Adapted from WorkBenchMark/robot (https://github.com/WorkBenchMark/robot, Apache-2.0): ``scene_builder.add_hollow_brick_geoms``
and ``plastic_contact.add_clutch_fit``. Changes: the body origin is the brick centre (theirs sits 9 mm above it), and the
bricks are attached to an ``MjSpec`` instead of written into a template file. See NOTICE.

Two contact models (report results separately; both are simulation approximations, not measured plastic):

* ``loose``: rigid hollow bricks with 0.2 mm clearance, held by gravity and friction.
* ``plastic``: adds internal ribs and 2 mm lead-ins with 0.05 mm nominal interference, so a pressed-in brick clutches.
  Needs ``dt`` around 0.5 ms and ``integrator="implicitfast"``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

STUD_PITCH, STUD_R, STUD_HH = 0.016, 0.0042, 0.002
HALF_H, WALL, ROOF = 0.0096, 0.0015, 0.002  # half body height, wall thickness, roof thickness
CLEARANCE = 0.0001  # per side: the outer size is 31.8 x 31.8 mm for a 2x2 (stud pitch 16 mm)
MASS = {"brick_2x2": 0.012, "brick_4x2": 0.022}
STUDS = {"brick_2x2": (2, 2), "brick_4x2": (4, 2)}
BRICKS = tuple(STUDS)
_RIB_Z = -0.0086  # rib centre height above the brick centre (their -0.0176 with the origin 9 mm higher)


def half_size(brick_type: str) -> tuple[float, float]:
    sx, sy = STUDS[brick_type]
    return sx * STUD_PITCH / 2 - CLEARANCE, sy * STUD_PITCH / 2 - CLEARANCE


@dataclass(frozen=True)
class PlasticContact:
    """Compliant stud fit. Numerical contact settings, not Young's modulus or measured ABS properties."""

    contact_dimensions: int = 6
    sliding_friction: float = 0.3
    torsional_friction_m: float = 0.001
    rolling_friction_m: float = 0.00005
    contact_time_constant_s: float = 0.03
    damping_ratio: float = 1.0

    def attributes(self) -> dict[str, str]:
        if self.contact_dimensions not in (3, 4, 6):
            raise ValueError("plastic contact dimensions must be 3, 4 or 6")
        values = (self.sliding_friction, self.torsional_friction_m, self.rolling_friction_m,
                  self.contact_time_constant_s, self.damping_ratio)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("plastic contact parameters must be finite and positive")
        return dict(condim=str(self.contact_dimensions), solref=f"{self.contact_time_constant_s} {self.damping_ratio}",
                    solimp=".9 .95 .001", priority="2", friction=" ".join(map(str, values[:3])))


def _hull(name: str, points) -> ET.Element:
    return ET.Element("mesh", name=name, vertex=" ".join(str(v) for p in points for v in p))


def _prism(sections) -> list[tuple[float, float, float]]:
    return [(x, y, z) for z, x0, x1, y0, y1 in sections for x, y in ((x0, y0), (x0, y1), (x1, y0), (x1, y1))]


def _hollow_geoms(body: ET.Element, brick_type: str) -> None:
    hx, hy = half_size(brick_type)
    sx, sy = STUDS[brick_type]
    bottom, ceiling = -HALF_H, HALF_H - ROOF
    wall_half, wall_z = (ceiling - bottom) / 2, (ceiling + bottom) / 2

    def geom(kind, size, pos, **attrs):
        return ET.SubElement(body, "geom", type=kind, size=" ".join(map(str, size)), pos=" ".join(map(str, pos)),
                             solref=".001 1", solimp=".9999 .9999 .0001", friction="1 .005 .0001", priority="1", **attrs)

    geom("box", [hx, hy, ROOF / 2], [0, 0, ceiling + ROOF / 2])
    for sign in (-1, 1):
        geom("box", [WALL / 2, hy, wall_half], [sign * (hx - WALL / 2), 0, wall_z])
        geom("box", [hx - WALL, WALL / 2, wall_half], [0, sign * (hy - WALL / 2), wall_z])
    radius, thickness = 0.0061, 0.0012  # underside tubes sit between studs, 16 wall segments each
    for ix in range(sx - 1):
        x = -(sx - 2) * STUD_PITCH / 2 + ix * STUD_PITCH
        for k in range(16):
            a = k * 2 * math.pi / 16
            geom("box", [thickness / 2, radius * math.tan(math.pi / 16), wall_half],
                 [x + radius * math.cos(a), radius * math.sin(a), wall_z], euler=f"0 0 {a}")
    for ix in range(sx):
        for iy in range(sy):
            geom("cylinder", [STUD_R, STUD_HH], [(ix - (sx - 1) / 2) * STUD_PITCH, (iy - (sy - 1) / 2) * STUD_PITCH,
                                                 HALF_H + STUD_HH])


def _clutch_fit(body: ET.Element, brick_type: str, contact: PlasticContact) -> list[ET.Element]:
    """Make the tubes compliant, add ribs with lead-ins; return the mesh assets the geoms refer to."""
    attrs, meshes = contact.attributes(), {}
    radius = 0.00655
    tangent = radius * math.tan(math.pi / 16)
    for index, g in enumerate(list(body.findall("geom"))):
        if g.get("type") != "box" or g.get("euler") is None:
            continue
        angle = float(g.get("euler").split()[2])
        pos, size = list(map(float, g.get("pos").split())), list(map(float, g.get("size").split()))
        pos[0] += 0.00045 * math.cos(angle)
        pos[1] += 0.00045 * math.sin(angle)
        # one convex hull joins the lead-in to the straight wall (two overlapping geoms expose an internal end face)
        meshes["clutch_tube"] = _hull("clutch_tube", _prism((
            (-size[2], -size[0] - 0.00045, size[0] - 0.00045, -tangent, tangent),
            (-size[2] + 0.002, -size[0], size[0], -tangent, tangent),
            (size[2], -size[0], size[0], -tangent, tangent))))
        g.set("pos", " ".join(map(str, pos)))
        g.set("type", "mesh")
        g.set("mesh", "clutch_tube")
        del g.attrib["size"]
        g.attrib.update(attrs)
    meshes["clutch_rib"] = _hull("clutch_rib", _prism((
        (-0.001, -0.001, 0.001, 0.0011, 0.0012), (0.001, -0.001, 0.001, -0.0012, 0.0012),
        (0.0162, -0.001, 0.001, -0.0012, 0.0012))))
    hx = 0.016 if brick_type == "brick_2x2" else 0.032
    xs = (-0.008, 0.008) if hx == 0.016 else (-0.024, -0.008, 0.008, 0.024)
    for sign in (-1, 1):
        for x in xs:
            ET.SubElement(body, "geom", type="mesh", mesh="clutch_rib", pos=f"{x} {sign * 0.01335} {_RIB_Z}",
                          euler=f"0 0 {0 if sign > 0 else math.pi}", **attrs)
        for y in (-0.008, 0.008):
            ET.SubElement(body, "geom", type="mesh", mesh="clutch_rib", pos=f"{sign * (hx - 0.00265)} {y} {_RIB_Z}",
                          euler=f"0 0 {-sign * math.pi / 2}", **attrs)
    # analytic box-box contact is unstable for nearly parallel shell faces: use identical convex hulls
    for index, g in enumerate(body.findall("geom")):
        if g.get("type") == "box":
            size = tuple(map(float, g.attrib.pop("size").split()))
            name = f"clutch_shell_{brick_type}_{index}"
            meshes[name] = _hull(name, [(x * size[0], y * size[1], z * size[2]) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
            g.set("type", "mesh")
            g.set("mesh", name)
    return list(meshes.values())


def brick_xml(brick_type: str, rgba: tuple[float, float, float, float], model: str = "loose",
              contact: PlasticContact = PlasticContact()) -> str:
    """A complete MJCF for one brick: body ``b`` with free joint ``free`` (origin at the brick centre), plus its mesh assets."""
    if brick_type not in BRICKS:
        raise ValueError(f"unknown brick type {brick_type!r}; known: {list(BRICKS)}")
    if model not in ("loose", "plastic"):
        raise ValueError(f"brick model must be 'loose' or 'plastic', got {model!r}")
    root = ET.Element("mujoco")
    assets = ET.SubElement(root, "asset")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="b")
    ET.SubElement(body, "freejoint", name="free")
    _hollow_geoms(body, brick_type)
    if model == "plastic":
        for mesh in _clutch_fit(body, brick_type, contact):
            assets.append(mesh)
    for g in body.findall("geom"):
        g.set("rgba", " ".join(map(str, rgba)))
    hx, hy = half_size(brick_type)
    sx, sy, sz = 2 * hx, 2 * hy, 2 * HALF_H
    m = MASS[brick_type]
    ET.SubElement(body, "inertial", pos="0 0 0", mass=str(m),
                  diaginertia=" ".join(map(str, [m * (sy * sy + sz * sz) / 12, m * (sx * sx + sz * sz) / 12, m * (sx * sx + sy * sy) / 12])))
    return ET.tostring(root, encoding="unicode")


def attach_brick(spec_, index: int, brick_type: str, rgba, pos, quat, model: str = "loose") -> None:
    """Attach brick ``index`` to ``spec_`` (a ``mujoco.MjSpec``): body ``brick_<i>_b``, joint ``brick_<i>_free``."""
    import mujoco

    child = mujoco.MjSpec.from_string(brick_xml(brick_type, tuple(rgba), model))
    spec_.attach(child, frame=spec_.worldbody.add_frame(pos=list(pos), quat=list(quat)), prefix=f"brick_{index}_")
