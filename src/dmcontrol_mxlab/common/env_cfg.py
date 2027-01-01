# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Default action and episode boundaries for the control suite."""

from motrix_env_core.config import configclass
from motrix_env_core.manager.env import ManagerBasedEnvCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg, time_out
from motrix_env_core.sim.read import DofPositionQuery, DofVelocityQuery

from dmcontrol_mxlab.common.mdp.actions import MotorCfg
from dmcontrol_mxlab.common.mdp.terminations import invalid_state

QPOS = DofPositionQuery()
QVEL = DofVelocityQuery()


def conditions(**extra: FuncTerminationCfg) -> dict[str, FuncTerminationCfg]:
    return {
        "invalid": FuncTerminationCfg(func=invalid_state, params={"position": QPOS, "velocity": QVEL}),
        "time_out": FuncTerminationCfg(func=time_out, time_out=True),
        **extra,
    }


@configclass
class ControlSuiteCfg(ManagerBasedEnvCfg):
    actions: dict[str, MotorCfg] = {"motors": MotorCfg()}
    terminations: dict[str, FuncTerminationCfg] = conditions()
