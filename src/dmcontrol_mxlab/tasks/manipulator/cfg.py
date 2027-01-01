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
from motrix_env_core.mdp.observations import body_joint_vel_obs
from motrix_env_core.mdp.rewards import action_rate_reward
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.selection.site import SiteSelector

from dmcontrol_mxlab.common.env_cfg import ControlSuiteCfg, conditions
from dmcontrol_mxlab.common.mdp.actions import MotorCfg
from dmcontrol_mxlab.common.mdp.metrics import mean_square
from dmcontrol_mxlab.common.mdp.observations import log_touch
from dmcontrol_mxlab.common.mdp.terminations import invalid_touch
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.manipulator import mdp

_ARM_JOINTS = ("arm_root", "arm_shoulder", "arm_elbow", "arm_wrist")
_ARM = JointSelector(
    entity=None,
    names=(*_ARM_JOINTS, "finger", "fingertip", "thumb", "thumbtip"),
)
_HAND = (
    "hand",
    "palm1",
    "palm2",
    "thumb1",
    "thumb2",
    "thumbtip1",
    "thumbtip2",
    "finger1",
    "finger2",
    "fingertip1",
    "fingertip2",
)
_GRASP = SiteSelector(entity=None, names=("grasp",))
_BALL = SiteSelector(entity=None, names=("ball",)).position
_TARGET = SiteSelector(entity=None, names=("target_ball",)).position
_TOUCH = SensorSelector(names=("palm_touch", "finger_touch", "thumb_touch", "fingertip_touch", "thumbtip_touch")).values
_TARGET_WRITE = BodySelector(entity=None, names="target_ball").write
_DT = 0.02


@configclass
class ManipulatorCfg(ControlSuiteCfg):
    def for_play(self) -> "ManipulatorCfg":
        return replace(self, max_episode_seconds=10.0)


@registry.envcfg("dm-manipulator-bring-ball")
def dm_manipulator_bring_ball() -> ControlSuiteCfg:
    """Control a manipulator to bring a ball to a target location.

    zh_CN: 控制机械臂把球移动到目标位置。
    """
    contact = GeomPairSelector(pairs=tuple((name, "ball") for name in _HAND)).colliding
    ball = JointSelector(entity=None, names=("ball_x", "ball_z", "ball_y"))
    reach = {"origin": _GRASP.position, "point": _BALL}
    delivery = {"origin": _BALL, "point": _TARGET}
    lift = {"ball": _BALL, "contacts": contact, "min_height": 0.04, "half_width": 0.4}
    return ManipulatorCfg(
        scene=ControlSuiteSceneCfg(
            file=str(Path(__file__).with_name("manipulator_bring_ball.xml")),
            system_camera=SystemCameraCfg(distance=1.55, elevation=0.0, azimuth=90.0, lookat=(0.0, 0.0, 0.46)),
        ),
        sim=SimCfg(dt=0.01),
        ctrl_dt=_DT,
        max_episode_seconds=4.0,
        render_spacing=2.5,
        actions={"motors": MotorCfg(clip=True)},
        events={
            "target": FuncEventCfg(
                mode="sim_reset", func=mdp.reset_target, params={"target": _TARGET_WRITE.kinematic_position}
            ),
            "ball": FuncEventCfg(mode="sim_reset", func=mdp.reset_ball, params={"position": ball.write.position}),
        },
        observations={
            "policy": {
                "joint_angles": FuncObservationCfg(func=mdp.joint_angles, params={"angles": _ARM.position}),
                "joint_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": _ARM.velocity}),
                "touch": FuncObservationCfg(func=log_touch, params={"touch": _TOUCH}),
                "ball_position": FuncObservationCfg(func=mdp.site_xz, params={"site": _BALL}),
                "ball_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": ball.velocity}),
                "to_ball": FuncObservationCfg(func=mdp.offset, params=reach),
                "to_target": FuncObservationCfg(func=mdp.offset, params=delivery),
            }
        },
        terminations=conditions(invalid_touch=FuncTerminationCfg(func=invalid_touch, params={"touch": _TOUCH})),
        metrics={
            "arm_speed_sq": FuncMetricCfg(
                func=mean_square, params={"values": JointSelector(entity=None, names=_ARM_JOINTS).velocity}
            ),
            "grasp_distance": FuncMetricCfg(func=mdp.distance, params=reach),
            "distance": FuncMetricCfg(func=mdp.distance, params=delivery),
            "lifted": FuncMetricCfg(func=mdp.lifted, params=lift),
        },
        rewards={
            "action_rate": FuncRewardCfg(func=action_rate_reward, weight=-0.01 / _DT, params={"action_name": "motors"}),
            "reach": FuncRewardCfg(func=mdp.approach, weight=0.25 / _DT, params={**reach, "scale": 0.15}),
            "lift": FuncRewardCfg(func=mdp.lift_reward, weight=0.15 / _DT, params=lift),
            "deliver": FuncRewardCfg(
                func=mdp.deliver, weight=0.6 / _DT, params={**lift, "target": _TARGET, "scale": 0.15}
            ),
        },
    )


registry.env("dm-manipulator-bring-ball")(ManagerEnv)
