# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import torch
from motrix_env_core.manager.context import ManagerContext

from dmcontrol_mxlab.common.mdp.observations import target_delta


def velocity_cost(
    ctx: ManagerContext,
    point: torch.Tensor,
    target: torch.Tensor,
    velocity: torch.Tensor,
    speed: float,
    braking_distance: float,
) -> torch.Tensor:
    offset = target_delta(ctx, point, target)
    desired = speed * offset / offset.norm(dim=-1, keepdim=True).clamp_min(braking_distance)
    return torch.log1p((desired - velocity).square().sum(-1))
