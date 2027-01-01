# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared motion, posture and distance measurements."""

import torch
from motrix_env_core.manager.context import ManagerContext

from dmcontrol_mxlab.common.mdp.observations import target_delta


def forward_speed(ctx: ManagerContext, velocity: torch.Tensor) -> torch.Tensor:
    return velocity[:, 0]


def body_height(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
    return position[:, 2]


def lateral_speed(ctx: ManagerContext, velocity: torch.Tensor) -> torch.Tensor:
    return velocity[:, 1]


def distance(ctx: ManagerContext, point: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return target_delta(ctx, point, target).norm(dim=-1)


def pitch_upright(ctx: ManagerContext, pitch: torch.Tensor) -> torch.Tensor:
    return pitch[:, 0].cos()


def upright(ctx: ManagerContext, quat: torch.Tensor) -> torch.Tensor:
    return 1 - 2 * quat[:, :2].square().sum(-1)


def mean_square(ctx: ManagerContext, values: torch.Tensor) -> torch.Tensor:
    return values.square().mean(dim=-1)
