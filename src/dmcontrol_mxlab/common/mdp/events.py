# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Batched simulation resets for compact selected rows."""

import torch
from motrix_env_core.manager.context import ManagerContext


def reset_uniform(ctx: ManagerContext, env_ids: torch.Tensor, value: torch.Tensor, span: float) -> None:
    """Fill the selected write buffer with independent samples in [-span, span]."""
    value.copy_((ctx.rand.uniform_like(value) * 2 - 1) * span)


def reset_joints(
    ctx: ManagerContext, env_ids: torch.Tensor, position: torch.Tensor, limits: torch.Tensor, span: float
) -> None:
    low = limits[:, 0].clamp_min(-span)
    high = limits[:, 1].clamp_max(span)
    position.copy_(torch.lerp(low, high, ctx.rand.uniform_like(position)))


def reset_planar(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    position: torch.Tensor,
    limits: torch.Tensor,
    random_pitch: bool,
    negative_pitch_fraction: float = 0.5,
) -> None:
    position.zero_()
    if random_pitch:
        u = ctx.rand.uniform((env_ids.numel(),))
        # Only change the training distribution. Evaluation and play retain
        # the full uniform range and consume exactly the same random draws.
        if ctx.max_common_steps > 0 and negative_pitch_fraction != 0.5:
            p = negative_pitch_fraction
            position[:, 2] = torch.where(u < p, u / p - 1, (u - p) / (1 - p)) * torch.pi
        else:
            position[:, 2] = (2 * u - 1) * torch.pi
    position[:, 3:] = torch.lerp(limits[3:, 0], limits[3:, 1], ctx.rand.uniform_like(position[:, 3:]))
