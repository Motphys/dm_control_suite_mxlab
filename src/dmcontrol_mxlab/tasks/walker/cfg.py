# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path
from typing import Literal

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SystemCameraCfg
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.metrics import FuncMetricCfg
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.observations import body_joint_vel_obs
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector

from dmcontrol_mxlab.common.env_cfg import ControlSuiteCfg
from dmcontrol_mxlab.common.mdp.actions import MotorCfg
from dmcontrol_mxlab.common.mdp.events import reset_planar
from dmcontrol_mxlab.common.mdp.metrics import body_height, forward_speed
from dmcontrol_mxlab.common.mdp.observations import height_obs
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.walker import mdp


@configclass
class StanderCfg(ControlSuiteCfg):
    def for_play(self) -> "StanderCfg":
        # Practice recovery frequently during training, then evaluate sustained balance.
        return replace(self, max_episode_seconds=25.0)


def _walker(gait: Literal["stand", "walk", "run"]) -> ControlSuiteCfg:
    speed = {"stand": 0.0, "walk": 1.0, "run": 5.0}[gait]
    dt = 0.02
    links = LinkSelector(
        entity=None, names=("torso", "right_thigh", "right_leg", "right_foot", "left_thigh", "left_leg", "left_foot")
    )
    root = ("rootz", "rootx", "rooty")
    legs = ("right_hip", "right_knee", "right_ankle", "left_hip", "left_knee", "left_ankle")
    joints = JointSelector(entity=None, names=root + legs)
    root_velocity = JointSelector(entity=None, names=root).velocity
    joint_velocity = JointSelector(entity=None, names=legs).velocity
    speed_sensor = SensorSelector(names=("torso_subtreelinvel",)).values
    torso = LinkSelector(entity=None, names="torso").position
    goal = {"torso": torso, "velocity": speed_sensor, "speed": speed, "height": 1.2}
    metrics = {
        "forward_speed": FuncMetricCfg(func=forward_speed, params={"velocity": speed_sensor}),
        "torso_height": FuncMetricCfg(func=body_height, params={"position": torso}),
    }
    motors = MotorCfg()
    # Manager integrates each weighted reward over the control step.
    posture = {"quats": links.quaternion, "torso": torso, "height": goal["height"]}
    reward_params = {**posture, "velocity": speed_sensor, "speed": speed}
    root_rate = FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": root_velocity})
    if gait == "stand":
        policy = {
            "torso_pitch": FuncObservationCfg(func=mdp.torso_pitch, params={"quats": links.quaternion}),
            "leg_pitch": FuncObservationCfg(func=mdp.leg_pitch, params={"quats": links.quaternion}),
            "torso_height": FuncObservationCfg(func=height_obs, params={"position": torso}),
            "root_velocity": root_rate,
            "joint_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": joint_velocity}),
        }
        metrics["torso_upright"] = FuncMetricCfg(func=mdp.torso_upright, params={"quats": links.quaternion})
        rewards = {"standing": FuncRewardCfg(func=mdp.standing_reward, weight=1 / dt, params=posture)}
    else:
        cycle = 1.05 if gait == "walk" else 0.72
        half_cycle = cycle / (2 * dt)
        motors = mdp.StepControlCfg(half_cycle=half_cycle)
        policy = {
            "torso_pitch": FuncObservationCfg(func=mdp.torso_pitch, params={"quats": links.quaternion}),
            "leg_pitch": FuncObservationCfg(
                func=mdp.step_leg_pitch, params={"quats": links.quaternion, "half_cycle": half_cycle}
            ),
            "torso_height": FuncObservationCfg(func=height_obs, params={"position": torso}),
            "root_velocity": root_rate,
            "joint_velocity": FuncObservationCfg(
                func=mdp.step_joint_velocity, params={"dof_vel": joint_velocity, "half_cycle": half_cycle}
            ),
            "phase": FuncObservationCfg(func=mdp.stride_phase, params={"half_cycle": half_cycle}),
        }
        metrics["at_goal"] = FuncMetricCfg(func=mdp.at_goal, params=goal)
        if gait == "walk":
            target_speed = 1.2
            rewards = {
                "standing": FuncRewardCfg(func=mdp.standing_reward, weight=0.25 / dt, params=posture),
                "forward": FuncRewardCfg(func=mdp.running_reward, weight=0.12 / dt, params=reward_params),
                "pace": FuncRewardCfg(
                    func=mdp.pace_reward,
                    weight=0.13 / dt,
                    params={**posture, "velocity": speed_sensor, "target_speed": target_speed},
                ),
                "foot_tracking": FuncRewardCfg(
                    func=mdp.foot_tracking_reward,
                    weight=0.50 / dt,
                    params={
                        **posture,
                        "feet": LinkSelector(entity=None, names=("right_foot", "left_foot")).position,
                        "cycle": cycle,
                        "stance": 0.59,
                        "clearance": 0.115,
                        "target_speed": target_speed,
                    },
                ),
            }
        else:
            rewards = {
                "standing": FuncRewardCfg(func=mdp.standing_reward, weight=0.4 / dt, params=posture),
                "running": FuncRewardCfg(
                    func=mdp.running_reward,
                    weight=0.6 / dt,
                    params={**reward_params, "speed": 5.6, "initial_speed": 1.0, "ramp_steps": round(300.0 / dt)},
                ),
            }

    cfg = StanderCfg if gait == "stand" else ControlSuiteCfg
    return cfg(
        scene=ControlSuiteSceneCfg(
            file=str(Path(__file__).with_name("walker.xml")),
            system_camera=SystemCameraCfg(distance=10.0, elevation=-20.0, azimuth=90.0),
        ),
        sim=SimCfg(dt=0.01),
        ctrl_dt=dt,
        max_episode_seconds=5.0 if gait == "stand" else 25.0,
        render_spacing=2.0,
        observations={"policy": policy},
        actions={"motors": motors},
        metrics=metrics,
        rewards=rewards,
        events={
            "pose": FuncEventCfg(
                mode="sim_reset",
                func=reset_planar,
                params={
                    "position": joints.write.position,
                    "limits": joints.default_position_limits,
                    "random_pitch": True,
                    "negative_pitch_fraction": 0.75 if gait == "run" else 0.5,
                },
            )
        },
    )


@registry.envcfg("dm-walker")
def dm_walker() -> ControlSuiteCfg:
    """Control the planar Walker to walk forward at a target speed.

    zh_CN: 控制平面 Walker 以目标速度向前行走。
    """
    return _walker("walk")


@registry.envcfg("dm-stander")
def dm_stander() -> ControlSuiteCfg:
    """Control the planar Walker to remain standing upright.

    zh_CN: 控制平面 Walker 保持直立站立。
    """
    return _walker("stand")


@registry.envcfg("dm-runner")
def dm_runner() -> ControlSuiteCfg:
    """Control the planar Walker to run at a high target speed.

    zh_CN: 控制平面 Walker 以较高目标速度奔跑。
    """
    return _walker("run")


registry.env("dm-walker")(ManagerEnv)
registry.env("dm-stander")(ManagerEnv)
registry.env("dm-runner")(ManagerEnv)
