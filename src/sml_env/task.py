"""Engine side of ``sml/warehouse`` and ``sml/workbench``. Needs torch, torchrl and MuJoCo (through robotenv).

Both tasks share one scene (arena + bricks); they differ in where the bricks start and in the progress measure:

* warehouse: delivery. Progress is the fraction of the raw bricks the orders need that sit on a workbench / hybrid surface
  of the chosen side (PRODUCE: the recipe's bricks; RECYCLE: the returned product's bricks).
* workbench: assembly. Progress is the fraction of orders done: a PRODUCE order is done when its bricks are stacked as the
  recipe says on a workbench, a RECYCLE order when every brick of the returned product lies loose on a workbench.

Observations (``task`` group, robot base frame): ``brick_pos`` (B, 3), ``brick_quat`` (B, 4), ``progress`` (1). The fixed
per-brick data (material id, order, layer) is on the task: ``material``, ``order``, ``layer``. Reward is ``progress``.
"""

from __future__ import annotations

import math

import torch
from torchrl.data import Composite, Unbounded

from robotenv.tasks.base import BaseTask

from . import scene, spec

XY_TOL = 0.002  # m: a seated brick's centre may be this far from the bottom brick's centre (stud clearance is 0.4 mm)
Z_TOL = 0.002  # m: and this far from its nominal height (a brick resting on the stud tops is 3.6 mm too high)
SURFACE = 0.15  # m: a brick counts as "on" a station when its centre is within this height above the surface


class SmlTask(BaseTask):
    def __init__(self, cfg):
        self.params = cfg.task.params
        self.task, self.bricks = scene.plan_bricks(self.params)
        self.top = spec.LEVELS[self.params.level]
        self._slots = {s.name: s for s in spec.arena_layout()}
        side = self.params.side
        self._work = [self._slots[f"side_{side}_{n}"] for n in ("workbench_1", "workbench_2", "hybrid_1")]
        self._bodies: list[int] = []
        self._adr: list[int] = []

    # --- model ----------------------------------------------------------------------

    def attach(self, spec_) -> None:
        scene.attach_arena(spec_, self.params, self.bricks)

    def bind(self, sim) -> None:
        import mujoco

        model, dev = sim.model, sim.device
        self._bodies, self._adr = [], []
        for b in self.bricks:
            self._bodies.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"brick_{b.index}_b"))
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"brick_{b.index}_free")
            self._adr.append(int(model.jnt_qposadr[jid]))
        home = torch.zeros(len(self.bricks), 7, dtype=torch.float64)
        for b in self.bricks:
            s = self._slots[b.station]
            x, y = scene.station_xy(s, b.local[0], b.local[1])
            home[b.index] = torch.tensor([x, y, self.top + b.local[2], math.cos(s.yaw / 2), 0, 0, math.sin(s.yaw / 2)])
        self._home = home
        self._group = torch.tensor([b.group for b in self.bricks])
        self.material = torch.tensor([b.material for b in self.bricks])
        self.order = torch.tensor([-1 if b.order is None else b.order for b in self.bricks])
        self.layer = torch.tensor([b.layer for b in self.bricks])
        # what the orders need delivered (warehouse): raw material id -> count
        need: dict[int, int] = {}
        for o in self.task.order_list:
            for m, _ in spec.product_bricks(o.product_id):
                need[m] = need.get(m, 0) + 1
        self._need = need
        self._dev = dev

    def observation_spec(self, num_envs: int):
        f32, nb = torch.float32, len(self.bricks)
        return Composite(
            brick_pos=Unbounded(shape=(num_envs, nb, 3), dtype=f32),
            brick_quat=Unbounded(shape=(num_envs, nb, 4), dtype=f32),
            progress=Unbounded(shape=(num_envs, 1), dtype=f32),
            shape=(num_envs,),
        )

    # --- reset ----------------------------------------------------------------------

    def reset(self, sim, mask, rand, injected) -> None:
        nb, j = len(self.bricks), self.params.brick_jitter
        jitter = (rand(sim.num_envs, nb, 2).to(torch.float64) - 0.5) * 2 * j  # the whole batch, whatever the mask
        for b in self.bricks:
            vals = self._home[b.index].repeat(sim.num_envs, 1)
            vals[:, :2] += jitter[:, b.group]  # a stack moves as one
            sim.write_qpos(self._adr[b.index], vals, mask)

    # --- observation, progress ------------------------------------------------------

    def _world(self, sim) -> torch.Tensor:
        return torch.stack([sim.body_pose(b, "world")[0] for b in self._bodies], dim=1)  # (N, B, 3)

    def _on_work(self, pos: torch.Tensor) -> torch.Tensor:
        """(N, B) bool: the brick centre is above a workbench / hybrid surface of the chosen side."""
        out = torch.zeros(pos.shape[:2], dtype=torch.bool, device=pos.device)
        for s in self._work:
            d = pos[..., :2] - torch.tensor([s.x, s.y], dtype=pos.dtype, device=pos.device)
            c, sn = math.cos(s.yaw), math.sin(s.yaw)
            lx, ly = c * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + c * d[..., 1]
            dz = pos[..., 2] - self.top
            out |= (lx.abs() < scene.HALF_X) & (ly.abs() < scene.HALF_Y) & (dz > 0) & (dz < SURFACE)
        return out

    def _progress(self, sim) -> torch.Tensor:
        """(N,) in [0, 1]."""
        pos = self._world(sim)
        on = self._on_work(pos)
        if self.params.name == "warehouse":
            total = sum(self._need.values())
            got = sum(torch.clamp((on & (self.material == m)).sum(1), max=n) for m, n in self._need.items())
            return got.float() / total
        done = []
        for oi, order in enumerate(self.task.order_list):
            idx = [b.index for b in self.bricks if b.order == oi]
            ok = on[:, idx].all(1)
            if order.order_type == spec.OT_PRODUCE:
                base = pos[:, idx[0]]  # the layer-0 brick
                for i in idx[1:]:
                    dxy = (pos[:, i, :2] - base[:, :2]).abs().max(-1).values
                    dz = pos[:, i, 2] - (base[:, 2] + self.bricks[i].layer * spec.DUPLO_H)
                    ok &= (dxy < XY_TOL) & (dz.abs() < Z_TOL)
            else:  # loose: every brick rests on the surface
                ok &= (pos[:, idx, 2] < self.top + spec.DUPLO_H).all(1)
            done.append(ok)
        return torch.stack(done, 1).float().mean(1)

    def observe(self, sim) -> dict[str, torch.Tensor]:
        pq = [sim.body_pose(b, "base") for b in self._bodies]
        return {
            "brick_pos": torch.stack([p for p, _ in pq], 1),
            "brick_quat": torch.stack([q for _, q in pq], 1),
            "progress": self._progress(sim).float().unsqueeze(-1),
        }

    def success(self, sim, obs) -> torch.Tensor:
        return obs["progress"] >= 1.0 - 1e-6

    def reward(self, sim, obs) -> torch.Tensor:
        return obs["progress"].float()
