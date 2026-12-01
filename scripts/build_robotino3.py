#!/usr/bin/env python
"""Convert the Robotino 3 of Carologistics' ``rcll_simulation_webots`` (a Webots PROTO) into a MuJoCo model.

Sources (both are read, nothing is guessed from memory):

* ``carologistics/rcll_simulation_webots``  ``robotino_simulation/protos/Robotino3.proto`` (MIT / Apache-2.0): body
  geometry, collision shape (cylinder r 0.2266, h 0.276), mass 20 kg, the 9 Sharp IR sensors, the wheel layout (via
  ``Robotino3Wheel.proto``), and ``config/omnidirectional_controllers.yaml`` (robot_radius 0.1826, wheel_radius 0.060).
* ``cyberbotics/webots`` R2023b ``projects/robots/festo/robotino3/protos`` (Apache-2.0): the visual meshes and the
  omni-wheel geometry (an IndexedFaceSet inside ``Robotino3Wheel.proto``, converted to OBJ here).

Webots frames: the Robot node is x-forward, y-left, z-up; the shell meshes are authored 90 degrees off and the PROTO rotates
them by +90 deg about z (and lifts them by 0.035 m). That is reproduced below.

Usage::

    python scripts/build_robotino3.py                   # downloads the sources (HTTPS) and writes the model
    python scripts/build_robotino3.py --src DIR         # DIR holds Robotino3.proto, Robotino3Wheel.proto, meshes/*.obj
    python scripts/build_robotino3.py --arm-only        # only rewrite robotino3_arm.xml (no download; meshes must exist)

Two models come out: ``robotino3.xml`` (the plain robot) and ``robotino3_arm.xml``: the same robot plus a 1-DoF hook lift
(a vertical slide carrying a flat hook that engages the hand-hold slot of a Eurobox).
"""

from __future__ import annotations

import argparse
import math
import re
import urllib.request
from pathlib import Path

CAROLOGISTICS = "https://raw.githubusercontent.com/carologistics/rcll_simulation_webots/6f59ae7e529de406cc1377c75b60cd830736d9bf"
WEBOTS = "https://raw.githubusercontent.com/cyberbotics/webots/R2023b/projects/robots/festo/robotino3/protos"
OUT = Path(__file__).resolve().parents[1] / "src" / "sml_env" / "robots" / "assets" / "robotino3"

# Robot geometry, from the proto / controller yaml
BASE_RADIUS = 0.1826  # wheel centre distance from the axis (robot_radius)
WHEEL_Z = 0.05915
WHEEL_R = 0.060  # rolling radius used by the ROS controller (the collision cylinder of the proto is 0.063)
SHELL_Z = 0.035
BODY_MASS = 20.0
WHEEL_MASS = 1.0
BODY_R, BODY_H, BODY_Z = 0.2266, 0.276, 0.153
# uniform solid cylinder (the PROTO gives only mass and the collision shape): Ixx = m(3r^2+h^2)/12, Izz = m r^2/2
I_XY = BODY_MASS * (3 * BODY_R**2 + BODY_H**2) / 12
I_Z = BODY_MASS * BODY_R**2 / 2

# (geom name, mesh, z, yaw rad, rgba)
WHITE, ALU, BLACK, GREY, BLUE = (0.93, 0.93, 0.93, 1), (0.77, 0.77, 0.78, 1), (0.12, 0.12, 0.12, 1), (0.32, 0.32, 0.32, 1), (0.15, 0.71, 0.93, 1)
SHELL = [
    ("bottom_support", "base_bottom_support", SHELL_Z, 0, ALU),
    ("half_ring", "base_metal_half_ring", SHELL_Z, 0, ALU),
    ("ir_ring", "base_ir_metal_ring", 0.019, -0.351375, ALU),
    ("ir_ring_cover", "base_ir_metal_ring_cover", SHELL_Z, 0, ALU),
    ("wheel_cover_0", "wheel_cover", SHELL_Z, 0, WHITE),
    ("wheel_cover_1", "wheel_cover", SHELL_Z, 2.0944, WHITE),
    ("wheel_cover_2", "wheel_cover", SHELL_Z, -2.0944, WHITE),
    ("black_rubber", "base_black_rubber", SHELL_Z, 0, BLACK),
    ("extension_plate", "base_extension_plate", SHELL_Z, 0, ALU),
    ("inner_separator", "base_metal_inner_separator", SHELL_Z, 0, BLACK),
    ("inner_separator_cap", "cap_0", SHELL_Z, 0, ALU),
    ("top_separator", "base_metal_top_separator", SHELL_Z, 0, BLACK),
    ("top_separator_cap", "cap_1", SHELL_Z, 0, ALU),
    ("side_sep_0", "side_sep", SHELL_Z, 4.18879, ALU),
    ("side_sep_1", "side_sep", SHELL_Z, 0, ALU),
    ("bumper", "base_metal_side_separator_2", SHELL_Z, 0, BLACK),
    ("head_white_cover", "head_white_cover", SHELL_Z, 0, WHITE),
    ("head_logo", "head_festo_logo", SHELL_Z, 0, BLUE),
    ("head_left_cover", "head_left_metal_cover", SHELL_Z, 0, ALU),
    ("head_right_cover", "head_right_metal_cover", SHELL_Z, 0, ALU),
    ("head_vga", "head_vga_port", SHELL_Z, 0, ALU),
    ("head_vga_cap", "cap_2", SHELL_Z, 0, BLACK),
    ("head_extension_plate", "head_extension_plate", SHELL_Z, 0, ALU),
    ("head_bottom_support", "head_bottom_support", SHELL_Z, 0, ALU),
    ("head_handle", "head_handle", SHELL_Z, 0, GREY),
    ("head_button", "head_button", SHELL_Z, 0, (0.48, 0.48, 0.48, 1)),
    ("head_button_light", "head_button_light", 0.0349, 0, BLUE),
]

# Sharp IR sensors: positions in the (90 deg rotated) shell frame, z 0.0566, each facing radially outward
IR_SHELL_XY = [(0, -0.2264), (0.1454, -0.1736), (0.223, -0.0394), (0.1963, 0.114), (0.0777, 0.2131), (-0.0772, 0.2133),
               (-0.196, 0.1133), (-0.2229, -0.0394), (-0.1455, -0.1735)]
IR_Z, IR_RANGE = 0.0566, 0.30  # Sharp GP2Y0A41SK0F: 4-30 cm

# Hook lift (``robotino3_arm.xml``). Frame of the carriage: origin on the front axis at the hook's underside, so the slide
# joint value ``lift`` is the height of the hook's underside above the floor. All boxes are (x0, x1, y0, y1, z0, z1) in the
# robot frame at lift = 0. The plate sits 0.265 m in front of the axis: with the body pressed against a shelf front edge it
# just touches the front wall of a Eurobox pushed against the rear rail (35 mm behind the edge).
LIFT_RANGE = (0.17, 0.92)  # m
LIFT_MASS = 1.5  # kg, carriage + hook (gravity-compensated)
LIFT_KP, LIFT_KV, LIFT_FORCE = 20000.0, 1500.0, 250.0
PLATE_X = (0.253, 0.265)  # the plate that the box front wall rests against (stops the box from swinging)
HOOK_LEN, HOOK_T, TOOTH_LEN, TOOTH_H = 0.020, 0.008, 0.008, 0.026  # bar beyond the plate, bar thickness, tooth size
HOOK_W = 0.070  # narrower than the 120 mm slot
ARM_CARRIAGE = [  # name, (x0, x1, y0, y1, z0, z1), rgba
    ("plate", (*PLATE_X, -0.11, 0.11, -0.10, 0.12), (0.85, 0.45, 0.10, 1)),
    ("bar", (PLATE_X[1], PLATE_X[1] + HOOK_LEN, -HOOK_W / 2, HOOK_W / 2, 0.0, HOOK_T), (0.85, 0.45, 0.10, 1)),
    ("tooth", (PLATE_X[1] + HOOK_LEN - TOOTH_LEN, PLATE_X[1] + HOOK_LEN, -HOOK_W / 2, HOOK_W / 2, 0.0, TOOTH_H), (0.85, 0.45, 0.10, 1)),
    ("slider_l", (0.185, PLATE_X[0], 0.08, 0.12, -0.02, 0.10), (0.55, 0.55, 0.58, 1)),  # wraps the guide post
    ("slider_r", (0.185, PLATE_X[0], -0.12, -0.08, -0.02, 0.10), (0.55, 0.55, 0.58, 1)),
]
# Pinch jaw: a pad above the box's top rim, sliding down (``jaw_joint``, 0 = open, value = travel) to clamp the rim against the
# hook bar. Boxes are hooked with the bar level with the slot, raised by the stroke, so the rim top is ~33 mm over the bar's underside.
JAW_RANGE, JAW_CLOSE = 0.040, 0.040  # m travel; the closed command overshoots the contact (rim top 0.033 above the bar underside, pad open at 0.060)
JAW_KP, JAW_KV, JAW_FORCE = 3000.0, 100.0, 80.0
JAW = [
    ("jaw_pad", (PLATE_X[1], PLATE_X[1] + HOOK_LEN + 0.002, -0.05, 0.05, 0.060, 0.070), (0.15, 0.15, 0.15, 1)),
    ("jaw_stem", (PLATE_X[1] + 0.010, PLATE_X[1] + HOOK_LEN + 0.002, -0.05, 0.05, 0.070, 0.110), (0.15, 0.15, 0.15, 1)),
]
ARM_MAST = [  # fixed to the base: two guide posts down the front flank of the body, a foot bracket on top, cross braces
    ("mast_l", (0.195, 0.215, 0.09, 0.11, 0.03, 1.03), (0.55, 0.55, 0.58, 1)),
    ("mast_r", (0.195, 0.215, -0.11, -0.09, 0.03, 1.03), (0.55, 0.55, 0.58, 1)),
    ("mast_top", (0.195, 0.215, -0.11, 0.11, 1.01, 1.03), (0.55, 0.55, 0.58, 1)),
    ("mast_base", (0.17, 0.215, -0.11, 0.11, 0.03, 0.06), (0.55, 0.55, 0.58, 1)),
    ("mast_foot", (0.08, 0.215, -0.11, 0.11, 0.291, 0.311), (0.55, 0.55, 0.58, 1)),
    ("mast_brace", (0.195, 0.215, -0.11, 0.11, 0.50, 0.52), (0.55, 0.55, 0.58, 1)),
]


def fetch(url: str, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:
        dst.write_bytes(r.read())


def face_set_to_obj(proto: str, def_name: str, dst: Path) -> None:
    """Write the ``IndexedFaceSet`` of the shape ``DEF <def_name>`` in ``proto`` as an OBJ file."""
    i = proto.index(f"DEF {def_name} Shape")
    pts = re.search(r"point \[(.*?)\]", proto[i:], re.S).group(1)
    idx = re.search(r"coordIndex \[(.*?)\]", proto[i:], re.S).group(1)
    pts = [tuple(map(float, p.split())) for p in re.split(r",\s*", pts.strip().rstrip(",")) if p.strip()]
    faces, cur = [], []
    for tok in re.split(r"[,\s]+", idx.strip()):
        if not tok:
            continue
        v = int(tok)
        if v == -1:
            faces.append(cur)
            cur = []
        else:
            cur.append(v)
    with dst.open("w") as f:
        f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in pts)
        f.writelines("f " + " ".join(str(v + 1) for v in face) + "\n" for face in faces if len(face) >= 3)


def build(src: Path | None) -> None:
    meshes = OUT / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    import shutil

    wheel_proto = OUT / ".cache" / "Robotino3Wheel.proto"
    body_proto = OUT / ".cache" / "Robotino3.proto"
    if src is None:
        fetch(f"{WEBOTS}/Robotino3Wheel.proto", wheel_proto)
        fetch(f"{CAROLOGISTICS}/robotino_simulation/protos/Robotino3.proto", body_proto)
    else:
        wheel_proto.parent.mkdir(parents=True, exist_ok=True)
        wheel_proto.write_bytes((src / "Robotino3Wheel.proto").read_bytes())
        body_proto.write_bytes((src / "Robotino3.proto").read_bytes())
    for _, mesh, *_ in SHELL:
        dst = meshes / f"{mesh}.obj"
        if src is None:
            fetch(f"{WEBOTS}/meshes/{mesh}.obj", dst)
        elif not dst.exists():
            dst.write_bytes((src / "meshes" / f"{mesh}.obj").read_bytes())
    wp = wheel_proto.read_text()
    face_set_to_obj(wp, "OMNIWHEEL", meshes / "wheel_hub.obj")
    face_set_to_obj(wp, "ROLLER", meshes / "wheel_rollers.obj")
    (OUT / "robotino3.xml").write_text(mjcf())
    shutil.rmtree(OUT / ".cache", ignore_errors=True)
    print(f"wrote {OUT / 'robotino3.xml'}")
    write_arm()


def write_arm() -> None:
    (OUT / "robotino3_arm.xml").write_text(mjcf(arm=True))
    print(f"wrote {OUT / 'robotino3_arm.xml'}")


def _box_geoms(items, indent: str, lift_visual: bool = True) -> str:
    """A visual and a collision geom for each ``(name, (x0, x1, y0, y1, z0, z1), rgba)`` box."""
    out = []
    for name, (x0, x1, y0, y1, z0, z1), rgba in items:
        size = f"{(x1 - x0) / 2:.5f} {(y1 - y0) / 2:.5f} {(z1 - z0) / 2:.5f}"
        pos = f"{(x0 + x1) / 2:.5f} {(y0 + y1) / 2:.5f} {(z0 + z1) / 2:.5f}"
        out.append(f'{indent}<geom name="{name}_visual" class="visual" type="box" size="{size}" pos="{pos}" rgba="{" ".join(map(str, rgba))}"/>')
        out.append(f'{indent}<geom name="{name}" class="collision" type="box" size="{size}" pos="{pos}" mass="0"/>')
    return "\n".join(out)


def mjcf(arm: bool = False) -> str:
    deg = math.degrees
    names = []
    for _, mesh, *_ in SHELL:
        if mesh not in names:
            names.append(mesh)
    assets = "\n".join(f'    <mesh name="{m}" file="{m}.obj"/>' for m in [*names, "wheel_hub", "wheel_rollers"])
    shell = "\n".join(
        f'      <geom class="visual" type="mesh" mesh="{mesh}" pos="0 0 {z}" euler="0 0 {deg(yaw):.5f}" rgba="{" ".join(map(str, rgba))}"/>'
        for _, mesh, z, yaw, rgba in SHELL
    )
    # shell frame -> robot frame is Rz(+90 deg): shell (x, y) -> robot (-y, x). IR sensors look radially outward.
    ir_bodies = []
    for i, (sx, sy) in enumerate(IR_SHELL_XY, start=1):
        x, y = -sy, sx
        n = math.hypot(x, y)
        ir_bodies.append(f'      <site name="ir{i}" pos="{x:.4f} {y:.4f} {IR_Z}" zaxis="{x / n:.5f} {y / n:.5f} 0" size="0.004"/>')
    ir = "\n".join(ir_bodies)
    wheels, wheel_joints, wheel_act = [], [], []
    # wheel k sits at angle 90 + (2k/3 + 0.5) * 180 deg ... = Rz(phi_k) (0, d); its axle (joint axis) is the local y = radial
    for k in range(3):
        phi = (k * 2 / 3 + 0.5) * math.pi
        wheels.append(f"""      <body name="wheel{k}_pivot" euler="0 0 {deg(phi):.5f}">
        <body name="wheel{k}_link" pos="0 {BASE_RADIUS} {WHEEL_Z}">
          <inertial pos="0 0 0" mass="{WHEEL_MASS}" diaginertia="0.0013 0.0020 0.0013"/>
          <joint name="wheel{k}_joint" axis="0 1 0" damping="0.01"/>
          <geom class="visual" type="mesh" mesh="wheel_hub" rgba="0.5 0.5 0.5 1"/>
          <geom class="visual" type="mesh" mesh="wheel_rollers" rgba="0.08 0.08 0.08 1"/>
        </body>
      </body>""")
        wheel_act.append(f'    <velocity name="wheel{k}_motor" joint="wheel{k}_joint" kv="0.5" ctrlrange="-137.46 137.46"/>')
        wheel_joints.append(f'    <jointpos name="wheel{k}_joint_sensor" joint="wheel{k}_joint"/>')
    wheels = "\n".join(wheels)
    wheel_act = "\n".join(wheel_act)
    wheel_joints = "\n".join(wheel_joints)
    ir_sensors = "\n".join(f'    <rangefinder name="ir{i}_sensor" site="ir{i}" cutoff="{IR_RANGE}"/>' for i in range(1, 10))

    arm_mast = arm_body = arm_act = arm_sensor = "\x00"
    if arm:
        arm_mast = _box_geoms(ARM_MAST, "      ")
        arm_body = f"""      <body name="lift_carriage" gravcomp="1">
        <inertial pos="{PLATE_X[1]} 0 0" mass="{LIFT_MASS}" diaginertia="0.01 0.01 0.01"/>
        <joint name="lift_joint" type="slide" axis="0 0 1" range="{LIFT_RANGE[0]} {LIFT_RANGE[1]}" damping="5"/>
        <site name="hook_tip" pos="{PLATE_X[1] + HOOK_LEN} 0 {HOOK_T / 2}" size="0.004"/>
{_box_geoms(ARM_CARRIAGE, "        ")}
        <body name="pinch_jaw" gravcomp="1">
          <inertial pos="{PLATE_X[1] + 0.01} 0 0.07" mass="0.2" diaginertia="0.001 0.001 0.001"/>
          <joint name="jaw_joint" type="slide" axis="0 0 -1" range="0 {JAW_RANGE}" damping="2"/>
{_box_geoms(JAW, "          ")}
        </body>
      </body>"""
        arm_act = f'    <position name="lift_motor" joint="lift_joint" kp="{LIFT_KP}" kv="{LIFT_KV}" ctrlrange="{LIFT_RANGE[0]} {LIFT_RANGE[1]}" forcerange="-{LIFT_FORCE} {LIFT_FORCE}"/>'
        arm_act += f'\n    <position name="jaw_motor" joint="jaw_joint" kp="{JAW_KP}" kv="{JAW_KV}" ctrlrange="0 {JAW_CLOSE}" forcerange="-{JAW_FORCE} {JAW_FORCE}"/>'
        arm_sensor = '    <jointpos name="lift_joint_sensor" joint="lift_joint"/>\n    <jointpos name="jaw_joint_sensor" joint="jaw_joint"/>'
    name = "robotino3_arm" if arm else "robotino3"
    note = (
        """
     robotino3_arm adds a hook lift and a pinch jaw on the front (two slides): a vertical slide (lift_joint, value = height of the hook's underside
     above the floor, driven by the position actuator lift_motor) that carries a plate with a flat hook (bar + tooth). Put the
     bar in the hand-hold slot of a Eurobox with the plate against the box's front wall, raise the lift ~20 mm so the tooth
     sits behind the wall's top rim, and drive back. The guide posts run down the front of the body and the carriage
     sliders wrap them (they overlap the collision-only body cylinder slightly)."""
        if arm
        else ""
    )

    text = f"""<!-- Festo Robotino 3 for MuJoCo. GENERATED by scripts/build_robotino3.py, do not edit by hand.
     Geometry, masses and sensor layout: carologistics/rcll_simulation_webots (robotino_simulation/protos/Robotino3.proto);
     visual meshes: cyberbotics/webots R2023b (Apache-2.0). See NOTICE.md next to this file.

     Frame: x forward, y left, z up (as in Webots / ROS). The base is holonomic by construction: three joints
     (base_x, base_y: slides along the WORLD axes; base_yaw: hinge) carry the robot, driven by velocity actuators, which
     is what the ROS controller (cmd_vel -> omnidirectional_controller) achieves with the real wheels. The three wheel
     joints (wheel0..2_joint, same names as in the Webots PROTO) are driven consistently with the base twist and are
     not in contact with the floor. Wheel k sits at 180, -60 and +60 degrees (k = 0, 1, 2), radial axle.{note} -->
<mujoco model="{name}">
  <compiler angle="degree" meshdir="meshes" autolimits="true"/>
  <option timestep="0.005" integrator="implicitfast"/>
  <default>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="2" mass="0"/>
    </default>
    <default class="collision">
      <geom group="3" contype="1" conaffinity="1" friction="0.6 0.005 0.0001"/>
    </default>
  </default>
  <asset>
{assets}
  </asset>
  <worldbody>
    <body name="base_link" pos="0 0 0">
      <inertial pos="0 0 {BODY_Z}" mass="{BODY_MASS}" diaginertia="{I_XY:.5f} {I_XY:.5f} {I_Z:.5f}"/>
      <joint name="base_x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="base_y" type="slide" axis="0 1 0" damping="0"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" damping="0"/>
      <geom name="body_collision" class="collision" type="cylinder" size="{BODY_R} {BODY_H / 2}" pos="0 0 {BODY_Z}"/>
      <body name="shell" euler="0 0 90">
{shell}
      </body>
{wheels}
      <site name="imu" pos="0 0 0.2" size="0.005"/>
{ir}
{arm_mast}
{arm_body}
    </body>
  </worldbody>
  <actuator>
    <velocity name="base_x_vel" joint="base_x" kv="400" ctrlrange="-10 10"/>
    <velocity name="base_y_vel" joint="base_y" kv="400" ctrlrange="-10 10"/>
    <velocity name="base_yaw_vel" joint="base_yaw" kv="60" ctrlrange="-6.3 6.3"/>
{wheel_act}
{arm_act}
  </actuator>
  <sensor>
    <framepos name="gps" objtype="site" objname="imu"/>
    <framequat name="inertial_unit" objtype="site" objname="imu"/>
    <gyro name="gyro" site="imu"/>
    <accelerometer name="accelerometer" site="imu"/>
{wheel_joints}
{ir_sensors}
{arm_sensor}
  </sensor>
</mujoco>
"""
    return text.replace("\x00\n", "")  # unused placeholders (no arm) leave no blank lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-only", action="store_true", help="only write robotino3_arm.xml (no download)")
    ap.add_argument("--src", type=Path, default=None, help="local directory with the PROTO files and meshes/ (skips the download)")
    a = ap.parse_args()
    write_arm() if a.arm_only else build(a.src)
