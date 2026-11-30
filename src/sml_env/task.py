"""Engine side of ``sml/duplo_build``. Needs torch, torchrl and MuJoCo (through robotenv).

The scene is the Material Flow arena (``material_flow``): Duplo bricks in Euroboxes on three shelves, and the Duplo Build station.
The task is to assemble ``params.product`` on the baseplate of Duplo Build, from whatever bricks of the right kind the robot takes
from the shelves.

Progress is the fraction of the product's bricks that are seated in the recipe: the layer-0 brick upright on the baseplate and
within ``Z_TOL`` of its seated height, every other brick of the recipe at its offset from that brick (``spec.product_slots``) within
``XY_TOL`` / ``Z_TOL``. Any brick of the right raw material counts; of several candidate bottom bricks the best one is used.

Observations (``task`` group, robot base frame): ``brick_pos`` (B, 3), ``brick_quat`` (B, 4), ``progress`` (1). The raw material id
of each brick is ``task.material`` (B,). Reward is ``progress``; success is progress 1.
"""

from __future__ import annotations

import math

import torch
from torchrl.data import Composite, Unbounded

from robotenv.tasks.base import BaseTask

from . import bricks as brick_models, material_flow as mf, spec

XY_TOL = 0.002  # m: a seated brick's centre may be this far from its recipe position (stud clearance is 0.4 mm)
Z_TOL = 0.002  # m: and this far from its nominal height (a brick resting on the stud tops is 3.6 mm too high)
UPRIGHT = 0.98  # cosine of the largest tilt of a brick that still counts


class SmlTask(BaseTask):
    def __init__(self, cfg):
        self.params = cfg.task.params
        self.parts = mf.plan_parts()
        self.boxes = mf.all_boxes()
        self.slots = spec.product_slots(self.params.product)
        self.base_z = mf.TABLE_TOP + mf.PLATE_T + brick_models.HALF_H  # centre height of a brick seated on the baseplate
        self._brick_adr: list[int] = []
        self._box_adr: list[int] = []
        self._bodies: list[int] = []

    # --- model ----------------------------------------------------------------------

    def attach(self, spec_) -> None:
        mf.attach_arena(spec_, brick_model=self.params.brick_model)

    def bind(self, sim) -> None:
        import mujoco

        model = sim.model

        def adr(joint):
            return int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)])

        self._bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"brick_{p.index}_b") for p in self.parts]
        self._brick_adr = [adr(f"brick_{p.index}_free") for p in self.parts]
        self._box_adr = [adr(f"{b.name}_free") for b in self.boxes]
        self._home_bricks = torch.tensor([[*p.pos, math.cos(p.yaw / 2), 0, 0, math.sin(p.yaw / 2)] for p in self.parts], dtype=torch.float64)
        self._home_boxes = torch.tensor([[b.x, b.y, b.z, math.cos(b.yaw / 2), 0, 0, math.sin(b.yaw / 2)] for b in self.boxes], dtype=torch.float64)
        self.material = torch.tensor([p.material for p in self.parts])
        self._plate = torch.tensor(mf.build_station().plate, dtype=torch.float64)

    def observation_spec(self, num_envs: int):
        f32, nb = torch.float32, len(self.parts)
        return Composite(
            brick_pos=Unbounded(shape=(num_envs, nb, 3), dtype=f32),
            brick_quat=Unbounded(shape=(num_envs, nb, 4), dtype=f32),
            progress=Unbounded(shape=(num_envs, 1), dtype=f32),
            shape=(num_envs,),
        )

    # --- reset ----------------------------------------------------------------------

    def reset(self, sim, mask, rand, injected) -> None:
        n, j = sim.num_envs, self.params.brick_jitter
        jitter = (rand(n, len(self.parts), 2).to(torch.float64) - 0.5) * 2 * j  # the whole batch, whatever the mask
        for i, adr in enumerate(self._box_adr):
            sim.write_qpos(adr, self._home_boxes[i].repeat(n, 1), mask)
        for i, adr in enumerate(self._brick_adr):
            vals = self._home_bricks[i].repeat(n, 1)
            vals[:, :2] += jitter[:, i]
            sim.write_qpos(adr, vals, mask)

    # --- observation, progress ------------------------------------------------------

    def _world(self, sim) -> tuple[torch.Tensor, torch.Tensor]:
        pq = [sim.body_pose(b, "world") for b in self._bodies]
        return torch.stack([p for p, _ in pq], 1), torch.stack([q for _, q in pq], 1)  # (N, B, 3), (N, B, 4) wxyz

    def _progress(self, sim) -> torch.Tensor:
        """(N,) in [0, 1]."""
        pos, quat = self._world(sim)
        pos, quat = pos.double(), quat.double()
        w, x, y, z = quat.unbind(-1)
        upright = (1 - 2 * (x * x + y * y)) > UPRIGHT
        xax = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)], -1)  # the brick's x axis in the world xy plane
        half = mf.PLATE / 2
        best = torch.zeros(pos.shape[0], dtype=torch.float64, device=pos.device)
        base_m = self.slots[0][0]
        for c in (self.material == base_m).nonzero().flatten().tolist():
            d = pos[:, c, :2] - self._plate.to(pos.device)
            ok = (d.abs() < half).all(-1) & ((pos[:, c, 2] - self.base_z).abs() < Z_TOL) & upright[:, c]
            score = ok.double()
            for m, layer, dx in self.slots[1:]:
                idx = (self.material == m).nonzero().flatten()
                want = pos[:, c, :2] + dx * xax[:, c]  # (N, 2)
                dxy = (pos[:, idx, :2] - want[:, None]).abs().max(-1).values
                dz = pos[:, idx, 2] - (pos[:, c, 2] + layer * spec.DUPLO_H)[:, None]
                hit = ((dxy < XY_TOL) & (dz.abs() < Z_TOL) & upright[:, idx]).any(1)
                score = score + (ok & hit).double()
            best = torch.maximum(best, score)
        return (best / len(self.slots)).float()

    def observe(self, sim) -> dict[str, torch.Tensor]:
        pq = [sim.body_pose(b, "base") for b in self._bodies]
        return {
            "brick_pos": torch.stack([p for p, _ in pq], 1),
            "brick_quat": torch.stack([q for _, q in pq], 1),
            "progress": self._progress(sim).unsqueeze(-1),
        }

    def success(self, sim, obs) -> torch.Tensor:
        return obs["progress"] >= 1.0 - 1e-6

    def reward(self, sim, obs) -> torch.Tensor:
        return obs["progress"].float()
