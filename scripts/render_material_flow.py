"""Render the Material Flow arena: a top-view plan (matplotlib, from the layout data) and, if a GL backend works, MuJoCo views.

    python scripts/render_material_flow.py            # writes docs/material_flow_top.png (+ docs/material_flow_view.png)
"""

import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from sml_env import eurobox as eb, material_flow as mf, spec

DOCS = Path(__file__).resolve().parents[1] / "docs"


def rect(ax, cx, cy, lx, ly, yaw=0.0, **kw):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(cx + c * x - s * y, cy + s * x + c * y) for x, y in ((-lx / 2, -ly / 2), (lx / 2, -ly / 2), (lx / 2, ly / 2), (-lx / 2, ly / 2))]
    ax.add_patch(Polygon(pts, closed=True, **kw))


def top_view(path):
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, mf.ARENA_X); ax.set_ylim(0, mf.ARENA_Y); ax.set_aspect("equal")
    ax.set_xticks(range(15)); ax.set_yticks(range(11)); ax.grid(color="#c9ccd1", lw=0.8)
    ax.set_title("Material Flow arena v1: Duplo shelves and Duplo Build (Euroboxes 600 x 400 mm, 1 cell = 1 x 1 m)")
    for c, r in mf.BUILD_CELLS:
        ax.add_patch(Rectangle((c, r), 1, 1, fc="#f2c4c0", ec="none"))
    for sh in mf.SHELVES:
        x, y, yaw = sh.pose()
        rect(ax, x, y, mf.SHELF_D, mf.SHELF_W, yaw, fc="#b89a6b", ec="#555", lw=1)
        fx, fy = math.cos(yaw), math.sin(yaw)
        ax.annotate("", xy=(x + fx * 0.75, y + fy * 0.75), xytext=(x + fx * 0.4, y + fy * 0.4), arrowprops=dict(arrowstyle="->", color="#333"))
        ax.text(x + fx * 0.95, y + fy * 0.95, sh.name, ha="center", va="center", fontsize=9)
    b = mf.build_station()
    ax.add_patch(Rectangle((b.x0, b.y0), b.x1 - b.x0, b.y1 - b.y0, fc="#a8aaae", ec="#555"))
    rect(ax, *b.plate, mf.PLATE, mf.PLATE, fc="#35a050", ec="#222")
    ax.text(*b.plate, "baseplate", ha="center", va="center", fontsize=8, color="white")
    ax.text((b.x0 + b.x1) / 2, 1.5, "Duplo Build", ha="center", fontsize=11, weight="bold", color="#8a2b25")
    for pb in mf.all_boxes():
        rect(ax, pb.x, pb.y, eb.LENGTH, eb.WIDTH, pb.yaw, fc=("#6b7f94" if pb.fill or pb.name.startswith("build") else "#aab4be"), ec="#222", lw=0.8, alpha=0.9)
    for p in mf.plan_parts():
        big = p.material > 4
        rect(ax, p.pos[0], p.pos[1], 0.0638 if big else 0.0318, 0.0318, p.yaw, fc=spec.RGBA[spec.brick_color(p.material)][:3], ec="#222", lw=0.4)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def mujoco_view(path):
    import mujoco

    os.environ.setdefault("MUJOCO_GL", "egl")  # headless without a GPU: MUJOCO_GL=glfw xvfb-run -a python ...
    s = mf.build_spec()
    s.visual.global_.offwidth, s.visual.global_.offheight = 960, 720
    m = s.compile(); d = mujoco.MjData(m)
    for _ in range(100):
        mujoco.mj_step(m, d)
    cams = {"shelves": ([2.0, 7.4, 2.6], [2.0, 9.5, 0.45]), "build": ([8.0, 3.2, 2.4], [8.0, 0.5, 0.75])}
    import numpy as np
    from PIL import Image
    imgs = []
    with mujoco.Renderer(m, 720, 960) as r:
        for eye, target in cams.values():
            cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            v = np.array(target) - np.array(eye); cam.lookat[:] = target; cam.distance = float(np.linalg.norm(v))
            cam.azimuth = math.degrees(math.atan2(v[1], v[0])); cam.elevation = math.degrees(math.asin(v[2] / np.linalg.norm(v)))
            r.update_scene(d, cam); imgs.append(r.render().copy())
    Image.fromarray(np.concatenate(imgs, axis=1)).save(path)


if __name__ == "__main__":
    top_view(DOCS / "material_flow_top.png")
    try:
        mujoco_view(DOCS / "material_flow_view.png")
    except Exception as e:  # no GL in this environment
        print("MuJoCo render skipped:", e, file=sys.stderr)
