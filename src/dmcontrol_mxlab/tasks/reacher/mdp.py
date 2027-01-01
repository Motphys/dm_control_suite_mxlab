# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Planar arm reset and target tracking."""

import math

import torch
from motrix_env_core.manager.context import ManagerContext

from dmcontrol_mxlab.common.mdp.metrics import distance


def reset_arm(ctx: ManagerContext, env_ids: torch.Tensor, arm: torch.Tensor, limits: torch.Tensor) -> None:
    u = ctx.rand.uniform_like(arm)
    arm[:, 0] = (2 * u[:, 0] - 1) * math.pi
    arm[:, 1] = torch.lerp(limits[1, 0], limits[1, 1], u[:, 1])


def reset_target(ctx: ManagerContext, env_ids: torch.Tensor, target: torch.Tensor, extent: float, y: float) -> None:
    target[:, 0] = (ctx.rand.uniform((env_ids.numel(),)) * 2 - 1) * extent
    target[:, 1] = y


def on_target(ctx: ManagerContext, point: torch.Tensor, target: torch.Tensor, radius: float) -> torch.Tensor:
    return distance(ctx, point, target) <= radius


def reach(ctx: ManagerContext, point: torch.Tensor, target: torch.Tensor, radius: float) -> torch.Tensor:
    return (2 - distance(ctx, point, target) / radius).clamp(0, 1).masked_fill(ctx.terminated, 0)
