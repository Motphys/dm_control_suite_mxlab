# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import torch
from motrix_env_core.manager.context import ManagerContext


def height_cost(ctx: ManagerContext, torso: torch.Tensor, height: float, scale: float) -> torch.Tensor:
    return (scale * (torso[:, 2] - height).square()).clamp_max(1)
