"""Festo Robotino 3 (the Carologistics RCLL robot) as a MuJoCo model plus its ROS-style drive interface.

The model is generated from Carologistics' Webots PROTO by ``scripts/build_robotino3.py``. The base is driven like the
ROS ``omnidirectional_controller`` does it: a body-frame twist ``(vx, vy, wz)``. Wheel speeds follow from the inverse
kinematics of three omni wheels at 180, -60 and +60 degrees (same sign convention as ``robotino_driver.cpp``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ROBOTINO3_XML = Path(__file__).parent / "assets" / "robotino3" / "robotino3.xml"
ROBOTINO3_ARM_XML = Path(__file__).parent / "assets" / "robotino3" / "robotino3_arm.xml"  # plus a 1-DoF hook lift

BASE_RADIUS = 0.1826  # m, wheel centre to the vertical axis (``robot_radius`` of the ROS controller)
WHEEL_RADIUS = 0.060  # m (``wheel_radius`` of the ROS controller)
BODY_RADIUS = 0.2266  # m, collision cylinder of the PROTO
WHEEL_ANGLES = np.radians([180.0, 300.0, 60.0])  # wheel0..2 around the base, 0 = front
IR_RANGE = 0.30  # m, Sharp GP2Y0A41SK0F
MAX_WHEEL_SPEED = 137.46  # rad/s (the PROTO: 10 m/s forwards)
LIFT_RANGE = (0.17, 0.92)  # m, height of the hook's underside above the floor
HOOK_REACH = 0.265 + 0.020  # m, front of the plate / tip of the hook bar in front of the robot axis
JAW_CLOSE, JAW_FORCE = 0.040, 80.0  # m (closed command), N
HOOK_STROKE = 0.020  # m, how far the lift rises after the bar is in the slot, to put the tooth behind the wall's rim


def wheel_speeds(vx: float, vy: float, wz: float) -> np.ndarray:
    """Wheel angular velocities (rad/s) of ``wheel0..2_joint`` for a body-frame twist (m/s, m/s, rad/s)."""
    t = np.stack([-np.sin(WHEEL_ANGLES), np.cos(WHEEL_ANGLES)])  # rolling direction of each wheel, in the body frame
    return -(t[0] * vx + t[1] * vy + BASE_RADIUS * wz) / WHEEL_RADIUS


def body_twist(w: np.ndarray) -> np.ndarray:
    """Inverse of :func:`wheel_speeds`: the body-frame twist ``(vx, vy, wz)`` of wheel speeds ``w``."""
    t = np.stack([-np.sin(WHEEL_ANGLES), np.cos(WHEEL_ANGLES), np.full(3, BASE_RADIUS)], axis=1)
    return np.linalg.solve(t, -WHEEL_RADIUS * np.asarray(w, float))


class Robotino3:
    """Handle on a Robotino 3 in a ``MjModel`` (standalone, or attached to a scene with prefix ``prefix``)."""

    def __init__(self, model, prefix: str = ""):
        import mujoco

        self.model = model
        n = lambda kind, name: mujoco.mj_name2id(model, kind, prefix + name)  # noqa: E731
        J, A, S = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_SENSOR
        self.qadr = np.array([model.jnt_qposadr[n(J, j)] for j in ("base_x", "base_y", "base_yaw")])
        self.vadr = np.array([model.jnt_dofadr[n(J, j)] for j in ("base_x", "base_y", "base_yaw")])
        self.base_act = np.array([n(A, f"base_{a}_vel") for a in ("x", "y", "yaw")])
        self.wheel_act = np.array([n(A, f"wheel{k}_motor") for k in range(3)])
        self.wheel_qadr = np.array([model.jnt_qposadr[n(J, f"wheel{k}_joint")] for k in range(3)])
        self.lift_act = n(A, "lift_motor")  # -1 on the plain robot
        self.has_lift = self.lift_act >= 0
        if self.has_lift:
            self.lift_qadr = model.jnt_qposadr[n(J, "lift_joint")]
            self.jaw_act = n(A, "jaw_motor")
            self.jaw_qadr = model.jnt_qposadr[n(J, "jaw_joint")]
        self._ir = [n(S, f"ir{i}_sensor") for i in range(1, 10)]
        self._ir_adr = [model.sensor_adr[i] for i in self._ir]

    def pose(self, data) -> np.ndarray:
        """``(x, y, yaw)`` in the world frame."""
        return data.qpos[self.qadr].copy()

    def set_pose(self, data, x: float, y: float, yaw: float = 0.0) -> None:
        data.qpos[self.qadr] = (x, y, yaw)

    def drive(self, data, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> None:
        """Command a body-frame twist (like ``/cmd_vel``). Call every step: velocity actuators hold the last command."""
        c, s = math.cos(data.qpos[self.qadr[2]]), math.sin(data.qpos[self.qadr[2]])
        data.ctrl[self.base_act] = (c * vx - s * vy, s * vx + c * vy, wz)
        data.ctrl[self.wheel_act] = np.clip(wheel_speeds(vx, vy, wz), -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED)

    def twist(self, data) -> np.ndarray:
        """Measured body-frame twist ``(vx, vy, wz)``."""
        wx, wy, wz = data.qvel[self.vadr]
        c, s = math.cos(data.qpos[self.qadr[2]]), math.sin(data.qpos[self.qadr[2]])
        return np.array([c * wx + s * wy, -s * wx + c * wy, wz])

    def set_lift(self, data, height: float) -> None:
        """Command the hook lift (``robotino3_arm.xml``): target height, m, of the hook's underside above the floor,
        clipped to ``LIFT_RANGE``. The position actuator holds it, so one call is enough."""
        data.ctrl[self.lift_act] = float(np.clip(height, *LIFT_RANGE))

    def lift_height(self, data) -> float:
        """Measured height of the hook's underside above the floor, m."""
        return float(data.qpos[self.lift_qadr])

    def pinch(self, data, closed: bool = True) -> None:
        """Close (``True``) or open the pinch jaw: its pad presses the rim of a hooked box against the hook bar
        (at most ``JAW_FORCE`` N). One call is enough, the actuator holds it."""
        data.ctrl[self.jaw_act] = JAW_CLOSE if closed else 0.0

    def jaw_travel(self, data) -> float:
        """How far the jaw pad has come down from fully open, m (about 0.027 when it holds a box rim)."""
        return float(data.qpos[self.jaw_qadr])

    def ir_distances(self, data) -> np.ndarray:
        """The 9 Sharp IR distances, m, in ``[0, 0.3]``; 0.3 (the maximum range) where nothing is in range. ``ir1`` faces
        forward, the others follow counter-clockwise."""
        d = np.array([data.sensordata[a] for a in self._ir_adr])
        return np.where((d < 0) | (d > IR_RANGE), IR_RANGE, d)


def hook_height(slot_bottom: float) -> float:
    """Lift height that puts the hook bar into a hand-hold slot whose lower edge is ``slot_bottom`` m above the floor
    (a 64/17 Eurobox on a shelf board with top ``z``: ``slot_bottom = z + 0.115``). Add ``HOOK_STROKE`` to hook it."""
    return slot_bottom + 0.002


def attach_robotino(spec_, prefix: str = "robotino_", arm: bool = False):
    """Add a Robotino 3 to ``spec_`` (a ``mujoco.MjSpec``, e.g. the arena), at the world origin. Its elements are named
    ``prefix + name``; wrap the compiled model with ``Robotino3(model, prefix)`` and place it with ``set_pose``.
    ``arm=True`` adds the 1-DoF hook lift for Euroboxes."""
    import mujoco

    child = mujoco.MjSpec.from_file(str(ROBOTINO3_ARM_XML if arm else ROBOTINO3_XML))
    frame = spec_.worldbody.add_frame()
    spec_.attach(child, prefix=prefix, frame=frame)
    return child
