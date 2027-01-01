# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import torch
from motrix_env_core.manager.context import ManagerContext

from dmcontrol_mxlab.common.mdp.terminations import exceeds_limit


def reset(ctx: ManagerContext, env_ids: torch.Tensor, position: torch.Tensor, radius: float) -> None:
    samples = torch.randn_like(position)
    position.copy_(torch.nn.functional.normalize(samples, dim=-1) * radius)


def success(
    ctx: ManagerContext, position: torch.Tensor, velocity: torch.Tensor, pos_tol: float, vel_tol: float
) -> torch.Tensor:
    return (position.norm(dim=-1) <= pos_tol) & (velocity.norm(dim=-1) <= vel_tol)


def magnitude(ctx: ManagerContext, value: torch.Tensor) -> torch.Tensor:
    return value.norm(dim=-1)


def quadratic_cost(ctx: ManagerContext, value: torch.Tensor) -> torch.Tensor:
    return 0.5 * value.square().sum(-1)


def excessive_speed(ctx: ManagerContext, velocity: torch.Tensor, limit: float, start_step: int) -> torch.Tensor:
    return (ctx.episode_steps + 1 >= start_step) & exceeds_limit(ctx, velocity, limit)
