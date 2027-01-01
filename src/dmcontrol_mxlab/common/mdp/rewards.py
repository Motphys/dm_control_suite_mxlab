# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Forward progress and velocity tracking shared by locomotion tasks."""

import torch
from motrix_env_core.manager.context import ManagerContext


def forward_progress(ctx: ManagerContext, velocity: torch.Tensor, goal: float) -> torch.Tensor:
    return (velocity[:, 0] / goal).clamp(0, 1)


def track_velocity_xy(posture: torch.Tensor, velocity: torch.Tensor, speed: float, width: float) -> torch.Tensor:
    """Scale the task's posture score by tracking world velocity (speed, 0)."""
    error = (velocity[:, 0] - speed).square() + velocity[:, 1].square()
    return posture / (1 + error / width**2)
