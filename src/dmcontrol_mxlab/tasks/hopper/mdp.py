# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import torch
from motrix_env_core.manager.context import ManagerContext

from dmcontrol_mxlab.common.mdp.rewards import forward_progress


def foot_contact(ctx: ManagerContext, touch: torch.Tensor) -> torch.Tensor:
    return (touch > 0).any(-1)


def relative_height(ctx: ManagerContext, torso: torch.Tensor, foot: torch.Tensor) -> torch.Tensor:
    return torso[:, 2] - foot[:, 2]


def excessive_velocity(ctx: ManagerContext, velocity: torch.Tensor, limit: float) -> torch.Tensor:
    return velocity.square().sum(-1) > limit**2


def standing(
    ctx: ManagerContext, torso: torch.Tensor, foot: torch.Tensor, pitch: torch.Tensor, height: float
) -> torch.Tensor:
    extension = (relative_height(ctx, torso, foot) / height).clamp(0, 1)
    return (extension.square() * (1 + pitch[:, 0].cos()) * 0.5).masked_fill(ctx.terminated, 0)


def forward(
    ctx: ManagerContext,
    torso: torch.Tensor,
    foot: torch.Tensor,
    pitch: torch.Tensor,
    height: float,
    speed: torch.Tensor,
    goal: float,
) -> torch.Tensor:
    return standing(ctx, torso, foot, pitch, height) * forward_progress(ctx, speed, goal)


def fallen(ctx: ManagerContext, torso: torch.Tensor, height: float, start_step: int) -> torch.Tensor:
    return (ctx.episode_steps + 1 >= start_step) & (torso[:, 2] < height)
