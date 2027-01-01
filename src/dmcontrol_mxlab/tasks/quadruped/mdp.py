# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Quadruped footfall control and locomotion objectives."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.math.quaternion import rotate_inverse
from motrix_env_core.sim.terrain import HeightFieldGrid, heightfield_lookup

from dmcontrol_mxlab.common.mdp.actions import MotorCfg, MotorControl
from dmcontrol_mxlab.common.mdp.metrics import upright
from dmcontrol_mxlab.common.mdp.observations import heading
from dmcontrol_mxlab.common.mdp.rewards import track_velocity_xy


@dataclass(frozen=True)
class TrotControl(MotorControl):
    reference: torch.Tensor
    scale: float
    ramp: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        phase = ctx.episode_steps.remainder(self.reference.shape[0])
        nominal = self.reference[phase]
        if self.ramp.numel():
            nominal = nominal * self.ramp[ctx.episode_steps.clamp_max(len(self.ramp) - 1)]
        targets = nominal + self.scale * actions.clamp(-1, 1)
        super().process(ctx, targets)


@configclass(kw_only=True)
class LegCycle:
    swing: float
    lift: float
    preload: float
    yaw_offset: float = 0.0
    extension: float = 0.0


@configclass(kw_only=True)
class TrotCfg(MotorCfg):
    period: int
    front: LegCycle
    rear: LegCycle
    lag: float
    scale: float
    ramp_steps: int = 0
    phase_lead: float = 0.0
    extend_sin: float = 0.0
    extend_cos: float = 0.0

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, shape=(model["bounds"].shape[0],))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> TrotControl:
        bounds = model["bounds"]
        phase = torch.arange(self.period, device=bounds.device) * (2 * math.pi / self.period)
        reference = bounds.new_zeros((self.period, 12))
        # Diagonal pairs share the phase sign. The two sides mirror the yaw axis.
        for leg, side in enumerate((1, -1, -1, 1)):
            sign = 1 if leg % 2 == 0 else -1
            cycle = self.front if leg < 2 else self.rear
            angle = phase + (self.phase_lead if leg < 2 else -self.phase_lead)
            reference[:, 3 * leg] = -side * (sign * cycle.swing * angle.cos() + cycle.yaw_offset)
            reference[:, 3 * leg + 1] = cycle.preload + sign * cycle.lift * (angle - self.lag).sin()
            reference[:, 3 * leg + 2] = cycle.extension + sign * (
                self.extend_sin * angle.sin() + self.extend_cos * angle.cos()
            )
        ramp = bounds.new_empty((0, 1))
        if self.ramp_steps:
            reference.clamp_(-1, 1)
            steps = torch.arange(1, self.ramp_steps + 1, device=bounds.device)
            ramp = (steps[:, None] / self.ramp_steps).sqrt()
        return TrotControl(bounds, self.clip, reference, self.scale, ramp)


def track_speed(
    ctx: ManagerContext, quat: torch.Tensor, velocity: torch.Tensor, goal: float, width: float
) -> torch.Tensor:
    score = track_velocity_xy(upright(ctx, quat).clamp_min(0), velocity, goal, width)
    return score.masked_fill(ctx.terminated, 0)


def radial_distance(ctx: ManagerContext, torso: torch.Tensor) -> torch.Tensor:
    return torso[:, :2].norm(dim=-1)


def escaped(ctx: ManagerContext, torso: torch.Tensor, radius: float) -> torch.Tensor:
    return radial_distance(ctx, torso) >= radius


def origin(ctx: ManagerContext, torso: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    return -rotate_inverse(quat, torso)


def terrain_profile(
    ctx: ManagerContext, torso: torch.Tensor, quat: torch.Tensor, grid: HeightFieldGrid, spacing: float
) -> torch.Tensor:
    """Body-to-terrain clearance across the rear, middle and two forward rows."""
    forward = torch.nn.functional.normalize(heading(ctx, quat), dim=-1) * spacing
    left = torch.stack((-forward[:, 1], forward[:, 0]), dim=1)
    center = torso[:, :2]
    rows = torch.stack((center - forward, center, center + forward, center + 2 * forward), dim=1)
    xy = torch.stack((rows + left[:, None], rows, rows - left[:, None]), dim=2).flatten(0, 2)
    surface = heightfield_lookup(grid, xy[:, 0], xy[:, 1])
    return torso[:, 2:] - surface.view(-1, 12).to(torso.dtype)


def reset_legs(ctx: ManagerContext, env_ids: torch.Tensor, position: torch.Tensor, span: float) -> None:
    # Each leg has three independent coordinates. Keep the coupling tendon
    # at zero and avoid an impulse from an inconsistent ankle at reset.
    yaw, pitch, knee = (ctx.rand.uniform((env_ids.numel(), 4, 3)) * 2 - 1).unbind(-1)
    position.copy_(torch.stack((yaw, pitch * 0.5, knee * 0.5, -(pitch + knee) * 0.5), -1).flatten(1) * span)


def reset_heading(ctx: ManagerContext, env_ids: torch.Tensor, rotation: torch.Tensor, span: float) -> None:
    half = (ctx.rand.uniform((env_ids.numel(),)) - 0.5) * span
    rotation.zero_()
    rotation[:, 2] = half.sin()
    rotation[:, 3] = half.cos()
