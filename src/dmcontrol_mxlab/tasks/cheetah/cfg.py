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
from motrix_env_core.sim.selection.sensor import SensorSelector

from dmcontrol_mxlab.common.env_cfg import ControlSuiteCfg
from dmcontrol_mxlab.common.mdp.events import reset_joints, reset_uniform
from dmcontrol_mxlab.common.mdp.metrics import body_height, forward_speed, pitch_upright
from dmcontrol_mxlab.common.mdp.rewards import forward_progress
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.cheetah import mdp

_DT = 0.02


@registry.envcfg("dm-cheetah")
def dm_cheetah() -> ControlSuiteCfg:
    """Drive the planar Cheetah forward as fast as possible.

    zh_CN: 驱动平面 Cheetah 尽可能快速地向前奔跑。
    """
    speed_sensor = SensorSelector(names=("torso_subtreelinvel",)).values
    root = JointSelector(entity=None, names=("rootz", "rooty"))
    pitch = JointSelector(entity=None, names=("rooty",))
    root_speed = JointSelector(entity=None, names=("rootx", "rootz", "rooty"))
    legs = JointSelector(entity=None, names=("bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"))
    torso = LinkSelector(entity=None, names="torso").position
    return ControlSuiteCfg(
        scene=ControlSuiteSceneCfg(
            file=str(Path(__file__).with_name("cheetah.xml")),
            system_camera=SystemCameraCfg(distance=10.0, elevation=-25.0, azimuth=90.0),
        ),
        sim=SimCfg(dt=0.01),
        ctrl_dt=_DT,
        max_episode_seconds=10.0,
        render_spacing=2.0,
        observations={
            "policy": {
                "root_pose": FuncObservationCfg(
                    func=body_joint_pos_rel_obs, params={"joint_pos": root.position, "defaults": root.default_position}
                ),
                "joint_position": FuncObservationCfg(
                    func=body_joint_pos_rel_obs, params={"joint_pos": legs.position, "defaults": legs.default_position}
                ),
                "root_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": root_speed.velocity}),
                "joint_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": legs.velocity}),
            }
        },
        metrics={
            "forward_speed": FuncMetricCfg(func=forward_speed, params={"velocity": speed_sensor}),
            "torso_height": FuncMetricCfg(func=body_height, params={"position": torso}),
            "upright": FuncMetricCfg(func=pitch_upright, params={"pitch": pitch.position}),
        },
        rewards={
            "speed": FuncRewardCfg(
                func=forward_progress, weight=1 / _DT, params={"velocity": speed_sensor, "goal": 10.0}
            ),
            "height_cost": FuncRewardCfg(
                func=mdp.height_cost, weight=-1 / _DT, params={"torso": torso, "height": 0.75, "scale": 1.5}
            ),
        },
        events={
            "pitch": FuncEventCfg(
                mode="sim_reset", func=reset_uniform, params={"value": pitch.write.position, "span": 0.07}
            ),
            "legs": FuncEventCfg(
                mode="sim_reset",
                func=reset_joints,
                params={"position": legs.write.position, "limits": legs.default_position_limits, "span": 0.1},
            ),
        },
    )


registry.env("dm-cheetah")(ManagerEnv)
