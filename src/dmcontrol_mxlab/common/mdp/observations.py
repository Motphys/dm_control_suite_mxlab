# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Policy inputs shared by multiple tasks."""

import math

import torch
from motrix_env_core.manager.context import ManagerContext


def target_delta(ctx: ManagerContext, point: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return target[:, :2] - point[:, :2]


def log_touch(ctx: ManagerContext, touch: torch.Tensor) -> torch.Tensor:
    return touch.log1p()


def height_obs(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
    return position[:, 2:3]


def stride_phase(ctx: ManagerContext, period: int) -> torch.Tensor:
    angle = ctx.episode_steps.remainder(period) * (2 * math.pi / period)
    return torch.stack((angle.sin(), angle.cos()), dim=-1)


def heading(ctx: ManagerContext, quat: torch.Tensor) -> torch.Tensor:
    x, y, z, w = quat.unbind(-1)
    return torch.stack((1 - 2 * (y.square() + z.square()), 2 * (x * y + w * z)), -1)
