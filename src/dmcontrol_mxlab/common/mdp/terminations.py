# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""State and sensor checks shared by multiple tasks."""

import torch
from motrix_env_core.manager.context import ManagerContext

from dmcontrol_mxlab.common.mdp.metrics import upright


def invalid_state(ctx: ManagerContext, position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    return position.isnan().any(-1) | velocity.isnan().any(-1)


def invalid_touch(ctx: ManagerContext, touch: torch.Tensor) -> torch.Tensor:
    return touch.isnan().any(-1)


def exceeds_limit(ctx: ManagerContext, value: torch.Tensor, limit: float) -> torch.Tensor:
    return (value.abs() > limit).any(-1)


def height_below(ctx: ManagerContext, position: torch.Tensor, minimum: float) -> torch.Tensor:
    return position[:, 2] < minimum


def tilted(ctx: ManagerContext, quat: torch.Tensor, minimum: float) -> torch.Tensor:
    return upright(ctx, quat) < minimum
