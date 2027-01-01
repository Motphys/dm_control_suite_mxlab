# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Consecutive time spent inside a planar target."""

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.shared import SharedDataCfg

from dmcontrol_mxlab.common.mdp.metrics import distance


@configclass
class StayCounterCfg(SharedDataCfg):
    def __call__(self, ctx: BuildContext) -> torch.Tensor:
        return torch.zeros(ctx.num_envs, dtype=torch.long)


def clear_counter(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
    ctx.shared["stay"].index_fill_(0, env_ids, 0)


def track(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    point: torch.Tensor,
    target: torch.Tensor,
    radius: float,
) -> None:
    stay = ctx.shared["stay"]
    inside = distance(ctx, point, target) < radius
    stay.copy_(torch.where(inside, stay + 1, 0))


def reached(ctx: ManagerContext, steps: int) -> torch.Tensor:
    return ctx.shared["stay"] >= steps
