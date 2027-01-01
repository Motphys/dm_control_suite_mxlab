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
from motrix_env_core.mdp.observations import (
    actions_obs,
    body_angular_velocity_obs,
    body_joint_pos_rel_obs,
    body_joint_vel_obs,
    body_projected_gravity_obs,
    link_linear_vel_obs,
)
from motrix_env_core.mdp.rewards import action_rate_reward
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector

from dmcontrol_mxlab.common.env_cfg import QVEL, ControlSuiteCfg, conditions
from dmcontrol_mxlab.common.mdp.events import reset_joints
from dmcontrol_mxlab.common.mdp.metrics import body_height, forward_speed, lateral_speed, upright
from dmcontrol_mxlab.common.mdp.observations import heading, height_obs, stride_phase
from dmcontrol_mxlab.common.mdp.terminations import exceeds_limit, height_below, tilted
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.humanoid import mdp


@configclass
class HumanoidCfg(ControlSuiteCfg):
    def for_play(self) -> "HumanoidCfg":
        return replace(self, max_episode_seconds=25.0)


def _humanoid(speed: float) -> ControlSuiteCfg:
    dt = 0.02
    torso = LinkSelector(entity=None, names="torso")
    head = LinkSelector(entity=None, names="head").position
    com = SensorSelector(names=("torso_subtreelinvel",)).values
    root = BodySelector(entity=None, names="torso").write
    leg = ("hip_x", "hip_z", "hip_y", "knee", "ankle_x", "ankle_y")
    arm = ("shoulder1", "shoulder2", "elbow")
    names = tuple(f"{side}_{joint}" for group in (leg, arm) for side in ("right", "left") for joint in group)
    joints = JointSelector(entity=None, names=("abdomen_y", "abdomen_z", "abdomen_x", *names))
    pose = {"head": head, "quat": torso.quaternion, "height": 1.47}
    policy = {
        "joint_position": FuncObservationCfg(
            func=body_joint_pos_rel_obs, params={"joint_pos": joints.position, "defaults": joints.default_position}
        ),
        "joint_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": joints.velocity}),
        "gravity": FuncObservationCfg(func=body_projected_gravity_obs, params={"base_quat": torso.quaternion}),
        "angular_velocity": FuncObservationCfg(
            func=body_angular_velocity_obs,
            params={"base_quat": torso.quaternion, "angular_velocity": torso.angular_velocity},
        ),
        "com_velocity": FuncObservationCfg(func=link_linear_vel_obs, params={"linear_velocity": com}),
        "height": FuncObservationCfg(func=height_obs, params={"position": head}),
    }
    metrics = {
        "head_height": FuncMetricCfg(func=body_height, params={"position": head}),
        "upright": FuncMetricCfg(func=upright, params={"quat": torso.quaternion}),
        "horizontal_speed": FuncMetricCfg(func=mdp.horizontal_speed, params={"velocity": com}),
    }
    if speed:
        policy["heading"] = FuncObservationCfg(func=heading, params={"quat": torso.quaternion})
        metrics["forward_speed"] = FuncMetricCfg(func=forward_speed, params={"velocity": com})
        running = speed > 1.0
        motors = mdp.StrideServoCfg(
            joints=joints,
            scale=0.55 if running else 0.3,
            kp=4.0,
            kd=0.05,
            period=28 if running else 40,
            swing=0.60 if running else 0.28,
            flexion=1.45 if running else 0.95,
            arm_pose=(0.67, -0.5, -0.95) if running else (0.67, -0.5, -1.35),
            arm_swing=0.45 if running else 0.25,
            arm_scale=0.1 if running else 0.05,
        )
        policy["phase"] = FuncObservationCfg(func=stride_phase, params={"period": motors.period})
        policy["previous_action"] = FuncObservationCfg(func=actions_obs, params={"action_name": "motors"})
        metrics["lateral_speed"] = FuncMetricCfg(func=lateral_speed, params={"velocity": com})
        rewards = {
            "stand": FuncRewardCfg(func=mdp.posture, weight=0.2 / dt, params=pose),
            "travel": FuncRewardCfg(
                func=mdp.run if running else mdp.travel,
                weight=0.8 / dt,
                params={**pose, "velocity": com, "speed": speed, "width": 1.5 if running else 0.6},
            ),
            "action_rate": FuncRewardCfg(
                func=action_rate_reward, weight=(-0.003 if running else -0.01) / dt, params={"action_name": "motors"}
            ),
        }
        if running:
            feet = ("right_foot", "left_foot")
            pairs = tuple((f"{side}_{foot}", "floor") for foot in feet for side in ("right", "left"))
            rewards["support_motion"] = FuncRewardCfg(
                func=mdp.support_motion,
                weight=-0.04 / dt,
                params={
                    "velocity": LinkSelector(entity=None, names=feet).linear_velocity,
                    "contact": GeomPairSelector(pairs=pairs).colliding,
                },
            )
    else:
        motors = mdp.JointServoCfg(joints=joints, scale=0.25, kp=4.0, kd=0.05)
        rewards = {
            "balance": FuncRewardCfg(func=mdp.balance, weight=1 / dt, params={**pose, "velocity": com, "scale": 0.5}),
            "action_rate": FuncRewardCfg(func=action_rate_reward, weight=-0.03 / dt, params={"action_name": "motors"}),
        }
    return HumanoidCfg(
        scene=ControlSuiteSceneCfg(
            file=str(Path(__file__).with_name("humanoid.xml")),
            system_camera=SystemCameraCfg(lookat=(0.0, 0.0, 0.82), distance=3.0, elevation=-7.0, azimuth=45.0),
        ),
        sim=SimCfg(dt=0.01),
        ctrl_dt=dt,
        max_episode_seconds=8.0 if speed > 1.0 else (4.0 if speed else 2.5),
        render_spacing=2.0,
        actions={"motors": motors},
        observations={"policy": policy},
        metrics=metrics,
        rewards=rewards,
        terminations=conditions(
            low_head=FuncTerminationCfg(func=height_below, params={"position": head, "minimum": 0.9}),
            tilted=FuncTerminationCfg(func=tilted, params={"quat": torso.quaternion, "minimum": 0.2}),
            excessive_speed=FuncTerminationCfg(func=exceeds_limit, params={"value": QVEL, "limit": 200.0}),
        ),
        events={
            "base": FuncEventCfg(
                mode="sim_reset", func=mdp.reset_base, params={"position": root.position, "height": 1.33}
            ),
            "joints": FuncEventCfg(
                mode="sim_reset",
                func=reset_joints,
                params={"position": joints.write.position, "limits": joints.default_position_limits, "span": 0.15},
            ),
            "velocity": FuncEventCfg(
                mode="sim_reset",
                func=mdp.reset_velocity,
                params={
                    "linear": root.linear_velocity,
                    "angular": root.angular_velocity,
                    "velocity": joints.write.velocity,
                    "span": 0.05,
                },
            ),
        },
    )


@registry.envcfg("dm-humanoid-run")
def dm_humanoid_run() -> ControlSuiteCfg:
    """Control the DM Control humanoid to run forward.

    zh_CN: 控制 DM Control 人形机器人高速向前奔跑。
    """
    return _humanoid(5.0)


@registry.envcfg("dm-humanoid-stand")
def dm_humanoid_stand() -> ControlSuiteCfg:
    """Control the DM Control humanoid to remain standing.

    zh_CN: 控制 DM Control 人形机器人保持站立。
    """
    return _humanoid(0.0)


@registry.envcfg("dm-humanoid-walk")
def dm_humanoid_walk() -> ControlSuiteCfg:
    """Control the DM Control humanoid to walk forward.

    zh_CN: 控制 DM Control 人形机器人向前行走。
    """
    return _humanoid(1.0)


registry.env("dm-humanoid-run")(ManagerEnv)
registry.env("dm-humanoid-stand")(ManagerEnv)
registry.env("dm-humanoid-walk")(ManagerEnv)
