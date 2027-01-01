# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config.scene import SystemCameraCfg
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.metrics import FuncMetricCfg
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.observations import body_joint_pos_rel_obs, body_joint_vel_obs
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector

from dmcontrol_mxlab.common.env_cfg import ControlSuiteCfg
from dmcontrol_mxlab.common.mdp.metrics import distance
from dmcontrol_mxlab.common.mdp.observations import target_delta
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.reacher import mdp

_DT = 0.02


@registry.envcfg("dm-reacher")
def dm_reacher() -> ControlSuiteCfg:
    """Move a two-link arm endpoint to a random target.

    zh_CN: 控制双关节机械臂末端到达随机目标。
    """
    arm = JointSelector(entity=None, names=("shoulder", "wrist"))
    tracking = {
        "point": LinkSelector(entity=None, names="finger").position,
        "target": LinkSelector(entity=None, names="target").position,
    }
    goal = {**tracking, "radius": 0.02}
    return ControlSuiteCfg(
        scene=ControlSuiteSceneCfg(
            file=str(Path(__file__).with_name("reacher.xml")),
            system_camera=SystemCameraCfg(distance=0.8, elevation=-89.0, azimuth=90.0),
        ),
        sim=SimCfg(dt=0.01),
        ctrl_dt=_DT,
        max_episode_seconds=6.0,
        render_spacing=0.5,
        observations={
            "policy": {
                "joint_position": FuncObservationCfg(
                    func=body_joint_pos_rel_obs, params={"joint_pos": arm.position, "defaults": arm.default_position}
                ),
                "target_delta": FuncObservationCfg(func=target_delta, params=tracking),
                "joint_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": arm.velocity}),
            }
        },
        metrics={
            "distance": FuncMetricCfg(func=distance, params=tracking),
            "on_target": FuncMetricCfg(func=mdp.on_target, params=goal),
        },
        rewards={"reach": FuncRewardCfg(func=mdp.reach, weight=1 / _DT, params=goal)},
        events={
            "arm_pose": FuncEventCfg(
                mode="sim_reset",
                func=mdp.reset_arm,
                params={"arm": arm.write.position, "limits": arm.default_position_limits},
            ),
            "target": FuncEventCfg(
                mode="sim_reset",
                func=mdp.reset_target,
                params={
                    "target": JointSelector(entity=None, names=("target_x", "target_y")).write.position,
                    "extent": 0.15,
                    "y": 0.15,
                },
            ),
        },
    )


registry.env("dm-reacher")(ManagerEnv)
