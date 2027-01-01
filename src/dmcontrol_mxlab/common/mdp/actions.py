# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Route direct motor commands to the selected actuators."""

from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.write import SimWrite

MOTORS = ActuatorSelector(entity=None)


@dataclass(frozen=True)
class MotorControl(ActionTerm):
    bounds: torch.Tensor
    clip: bool

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        if self.clip:
            actions = actions.clamp(self.bounds[:, 0], self.bounds[:, 1])
        self.sim["ctrl"].copy_(actions)


@configclass(kw_only=True)
class MotorCfg(ActionCfg):
    actuators: ActuatorSelector = MOTORS
    clip: bool = False

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimWrite]:
        return {"bounds": self.actuators.default_range, "ctrl": self.actuators.write.ctrl}

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        bounds = model["bounds"].cpu().numpy()
        return gym.spaces.Box(bounds[:, 0], bounds[:, 1])

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> MotorControl:
        return MotorControl(model["bounds"], self.clip)
