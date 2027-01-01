# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from motrix_env_core.manager.context import ManagerContext


def reset_target(ctx: ManagerContext, env_ids: torch.Tensor, target: torch.Tensor) -> None:
    u = ctx.rand.uniform((env_ids.numel(), 2))
    target[:, 0] = 0.8 * u[:, 0] - 0.4
    target[:, 1] = 0.001
    target[:, 2] = 0.3 * u[:, 1] + 0.1


def reset_ball(ctx: ManagerContext, env_ids: torch.Tensor, position: torch.Tensor) -> None:
    u = ctx.rand.uniform_like(position)
    position[:, 0] = 0.8 * u[:, 0] - 0.4
    position[:, 1] = 0.5 * u[:, 1] + 0.2
    position[:, 2] = 2 * math.pi * u[:, 2]


def joint_angles(ctx: ManagerContext, angles: torch.Tensor) -> torch.Tensor:
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


def site_xz(ctx: ManagerContext, site: torch.Tensor) -> torch.Tensor:
    return site[:, 0, ::2]


def offset(ctx: ManagerContext, origin: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    return site_xz(ctx, point) - site_xz(ctx, origin)


def distance(ctx: ManagerContext, origin: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    return offset(ctx, origin, point).norm(dim=-1)


def lifted(
    ctx: ManagerContext, ball: torch.Tensor, contacts: torch.Tensor, min_height: float, half_width: float
) -> torch.Tensor:
    # Beyond either edge of the table the supporting wall rises at 45 degrees.
    support = (ball[:, 0, 0].abs() - half_width).clamp_min(0)
    return (ball[:, 0, 2] - support > min_height) & contacts.any(-1)


def approach(ctx: ManagerContext, origin: torch.Tensor, point: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.exp(-distance(ctx, origin, point) / scale).masked_fill(ctx.terminated, 0)


def lift_reward(
    ctx: ManagerContext, ball: torch.Tensor, contacts: torch.Tensor, min_height: float, half_width: float
) -> torch.Tensor:
    return (lifted(ctx, ball, contacts, min_height, half_width) & ~ctx.terminated).float()


def deliver(
    ctx: ManagerContext,
    ball: torch.Tensor,
    contacts: torch.Tensor,
    min_height: float,
    half_width: float,
    target: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return approach(ctx, ball, target, scale) * lifted(ctx, ball, contacts, min_height, half_width)
