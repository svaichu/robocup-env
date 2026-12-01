"""Render the Robotino with hook lift carrying a Eurobox out of a shelf (docs/robotino_arm_*.png).

    MUJOCO_GL=glfw xvfb-run -a python scripts/render_robotino_arm.py
"""
import math

import imageio.v2 as iio
import mujoco
from sml_env import material_flow as mf
from sml_env.robots import attach_robotino, Robotino3, hook_height
from sml_env.robots.robotino3 import HOOK_STROKE
s=mujoco.MjSpec(); mf.attach_arena(s); attach_robotino(s,prefix="r_",arm=True)
m=s.compile(); d=mujoco.MjData(m); r=Robotino3(m,"r_")
tgt=[b for b in mf.all_boxes() if b.name=="duplo_1_t0_0"][0]
slot=tgt.z+0.115
r.set_pose(d,tgt.x,8.0,math.pi/2); r.set_lift(d,hook_height(slot)); d.qpos[r.lift_qadr]=hook_height(slot); mujoco.mj_forward(m,d)
def run(t,**k):
    for _ in range(int(t/m.opt.timestep)): r.drive(d,**k); mujoco.mj_step(m,d)
run(1); run(9,vx=.15); r.set_lift(d,hook_height(slot)+HOOK_STROKE); run(1.5); r.pinch(d); run(1); run(3,vx=-.15); run(1)
r.set_lift(d,0.45); run(2); run(2,vx=-.3); run(1.5,wz=.6)
x,y,yaw=r.pose(d); m.vis.global_.offwidth=1600; m.vis.global_.offheight=900
rd=mujoco.Renderer(m,900,1600)
cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE
yd=yaw*180/math.pi
for name,(az,el,dist) in {"a":(yd+90,-12,1.7),"b":(yd+55,-25,1.9)}.items():
    cam.lookat[:]=[x+0.3*math.cos(yaw),y+0.3*math.sin(yaw),0.28]; cam.azimuth=az; cam.elevation=el; cam.distance=dist
    opt=mujoco.MjvOption(); opt.geomgroup[:]=[1,1,1,0,0,0]; opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER]=0
    rd.update_scene(d,cam,opt); iio.imwrite(f"/home/user/robocup-env/docs/robotino_arm_{name}.png",rd.render())

# the robot alone with the lift raised, to show how the lift is mounted
s = mujoco.MjSpec(); attach_robotino(s, prefix="r_", arm=True); s.visual.global_.offwidth, s.visual.global_.offheight = 1600, 900
s.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.4, 0.4, 0.42, 1], contype=0, conaffinity=0)
m = s.compile(); d = mujoco.MjData(m); r = Robotino3(m, "r_")
r.set_lift(d, 0.55); d.qpos[r.lift_qadr] = 0.55; mujoco.mj_forward(m, d)
rd = mujoco.Renderer(m, 900, 1600)
for name, (az, el) in {"c": (35, -18), "d": (110, -10)}.items():
    cam.lookat[:] = [0.1, 0, 0.5]; cam.azimuth = az; cam.elevation = el; cam.distance = 2.0
    rd.update_scene(d, cam, opt); iio.imwrite(f"/home/user/robocup-env/docs/robotino_arm_{name}.png", rd.render())
