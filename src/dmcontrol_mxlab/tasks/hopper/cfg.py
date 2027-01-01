# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SystemCameraCfg
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.metrics import FuncMetricCfg
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg
from motrix_env_core.mdp.observations import body_joint_pos_rel_obs, body_joint_vel_obs
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector

from dmcontrol_mxlab.common.env_cfg import ControlSuiteCfg, conditions
from dmcontrol_mxlab.common.mdp.events import reset_planar
from dmcontrol_mxlab.common.mdp.metrics import body_height, forward_speed, pitch_upright
from dmcontrol_mxlab.common.mdp.observations import log_touch
from dmcontrol_mxlab.common.mdp.terminations import invalid_touch
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.hopper import mdp


@configclass
class HopperCfg(ControlSuiteCfg):
    def for_play(self) -> "HopperCfg":
        return replace(self, max_episode_seconds=20.0)


def _hopper(goal: float) -> ControlSuiteCfg:
    dt = 0.02
    joints = JointSelector(entity=None, names=("rootx", "rootz", "rooty", "waist", "hip", "knee", "ankle"))
    touch = SensorSelector(names=("touch_toe", "touch_heel")).values
    speed_sensor = SensorSelector(names=("torso_subtreelinvel",)).values
    torso = LinkSelector(entity=None, names="torso").position
    root = JointSelector(entity=None, names=("rootz", "rooty"))
    root_motion = JointSelector(entity=None, names=("rootx", "rootz", "rooty"))
    leg = JointSelector(entity=None, names=("waist", "hip", "knee", "ankle"))
    lower = JointSelector(entity=None, names=("hip", "knee", "ankle"))
    pitch = JointSelector(entity=None, names=("rooty",)).position
    heights = {"torso": torso, "foot": LinkSelector(entity=None, names="foot").position}
    posture = {**heights, "pitch": pitch, "height": 0.85}
    rewards = {}
    stops = {}
    if goal:
        rewards["standing"] = FuncRewardCfg(func=mdp.standing, weight=0.12 / dt, params=posture)
        rewards["forward"] = FuncRewardCfg(
            func=mdp.forward,
            weight=0.88 / dt,
            params={**posture, "speed": speed_sensor, "goal": goal},
        )
        stops["fallen"] = FuncTerminationCfg(
            func=mdp.fallen, params={"torso": torso, "height": 0.5, "start_step": round(2.5 / dt)}
        )
    else:
        rewards["standing"] = FuncRewardCfg(func=mdp.standing, weight=1 / dt, params=posture)
    return HopperCfg(
        scene=ControlSuiteSceneCfg(
            file=str(Path(__file__).with_name("hopper.xml")),
            system_camera=SystemCameraCfg(distance=7.0, elevation=-25.0, azimuth=90.0),
        ),
        sim=SimCfg(dt=0.01),
        ctrl_dt=dt,
        max_episode_seconds=5.0,
        render_spacing=1.5,
        observations={
            "policy": {
                "root_pose": FuncObservationCfg(
                    func=body_joint_pos_rel_obs, params={"joint_pos": root.position, "defaults": root.default_position}
                ),
                "joint_position": FuncObservationCfg(
                    func=body_joint_pos_rel_obs, params={"joint_pos": leg.position, "defaults": leg.default_position}
                ),
                "root_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": root_motion.velocity}),
                "joint_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": leg.velocity}),
                "touch": FuncObservationCfg(func=log_touch, params={"touch": touch}),
            }
        },
        metrics={
            "forward_speed": FuncMetricCfg(func=forward_speed, params={"velocity": speed_sensor}),
            "torso_height": FuncMetricCfg(func=body_height, params={"position": torso}),
            "relative_height": FuncMetricCfg(func=mdp.relative_height, params=heights),
            "upright": FuncMetricCfg(func=pitch_upright, params={"pitch": pitch}),
            "foot_contact": FuncMetricCfg(func=mdp.foot_contact, params={"touch": touch}),
        },
        rewards=rewards,
        terminations=conditions(
            **stops,
            excessive_velocity=FuncTerminationCfg(
                func=mdp.excessive_velocity, params={"velocity": lower.velocity, "limit": 1e4}
            ),
            invalid_touch=FuncTerminationCfg(func=invalid_touch, params={"touch": touch}),
        ),
        events={
            "pose": FuncEventCfg(
                mode="sim_reset",
                func=reset_planar,
                params={
                    "position": joints.write.position,
                    "limits": joints.default_position_limits,
                    "random_pitch": False,
                },
            )
        },
    )


@registry.envcfg("dm-hopper-stand")
def dm_hopper_stand() -> ControlSuiteCfg:
    """Keep the one-legged Hopper standing upright.

    zh_CN: 让单腿 Hopper 保持直立站立。
    """
    return _hopper(0.0)


@registry.envcfg("dm-hopper-hop")
def dm_hopper_hop() -> ControlSuiteCfg:
    """Keep the one-legged Hopper upright while hopping forward.

    zh_CN: 让单腿 Hopper 保持直立并向前跳跃。
    """
    return _hopper(2.5)


registry.env("dm-hopper-stand")(ManagerEnv)
registry.env("dm-hopper-hop")(ManagerEnv)
