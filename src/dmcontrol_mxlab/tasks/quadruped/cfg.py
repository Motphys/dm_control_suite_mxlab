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
    body_linear_velocity_obs,
    body_projected_gravity_obs,
    link_linear_vel_obs,
)
from motrix_env_core.mdp.rewards import action_rate_reward
from motrix_env_core.mdp.terminations import colliding_termination
from motrix_env_core.sim.model import TerrainHeightQuery
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector

from dmcontrol_mxlab.common.env_cfg import ControlSuiteCfg, conditions
from dmcontrol_mxlab.common.mdp.actions import MotorCfg
from dmcontrol_mxlab.common.mdp.dwell import StayCounterCfg, clear_counter, reached, track
from dmcontrol_mxlab.common.mdp.metrics import body_height, distance, forward_speed, lateral_speed, upright
from dmcontrol_mxlab.common.mdp.observations import heading, height_obs, stride_phase
from dmcontrol_mxlab.common.mdp.terminations import height_below, tilted
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.quadruped import fetch, mdp

_TORSO = LinkSelector(entity=None, names="torso")
_FRAME = {"torso": _TORSO.position, "quat": _TORSO.quaternion}
_LEGS = ("front_left", "front_right", "back_right", "back_left")
_JOINTS = JointSelector(
    entity=None, names=tuple(f"{joint}_{leg}" for leg in _LEGS for joint in ("yaw", "pitch", "knee", "ankle"))
)
_DT = 0.02


@configclass
class QuadrupedCfg(ControlSuiteCfg):
    def for_play(self) -> "QuadrupedCfg":
        events = {name: cfg for name, cfg in self.events.items() if name != "heading_reset"}
        return replace(self, max_episode_seconds=20.0, events=events)


def _base(model: str) -> QuadrupedCfg:
    return QuadrupedCfg(
        scene=ControlSuiteSceneCfg(
            file=str(Path(__file__).with_name(model)),
            system_camera=SystemCameraCfg(distance=3.8, elevation=-19.0, azimuth=110.0),
        ),
        sim=SimCfg(dt=0.01),
        ctrl_dt=_DT,
        max_episode_seconds=4.0,
        render_spacing=2.5,
        actions={"motors": MotorCfg(clip=True)},
        observations={
            "policy": {
                "joint_position": FuncObservationCfg(
                    func=body_joint_pos_rel_obs,
                    params={"joint_pos": _JOINTS.position, "defaults": _JOINTS.default_position},
                ),
                "joint_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": _JOINTS.velocity}),
                "gravity": FuncObservationCfg(func=body_projected_gravity_obs, params={"base_quat": _TORSO.quaternion}),
                "angular_velocity": FuncObservationCfg(
                    func=body_angular_velocity_obs,
                    params={"base_quat": _TORSO.quaternion, "angular_velocity": _TORSO.angular_velocity},
                ),
                "velocity": FuncObservationCfg(
                    func=link_linear_vel_obs, params={"linear_velocity": _TORSO.linear_velocity}
                ),
                "height": FuncObservationCfg(func=height_obs, params={"position": _TORSO.position}),
                "previous_action": FuncObservationCfg(func=actions_obs, params={"action_name": "motors"}),
            }
        },
        terminations=conditions(
            low_body=FuncTerminationCfg(func=height_below, params={"position": _TORSO.position, "minimum": 0.22}),
            tilted=FuncTerminationCfg(func=tilted, params={"quat": _TORSO.quaternion, "minimum": 0.4}),
        ),
        events={
            "joints": FuncEventCfg(
                mode="sim_reset",
                func=mdp.reset_legs,
                params={"position": _JOINTS.write.position, "span": 0.04},
            )
        },
    )


def _walk_motor() -> mdp.TrotCfg:
    walk = mdp.LegCycle(swing=0.28, lift=0.77, preload=0.10)
    return mdp.TrotCfg(clip=True, period=24, front=walk, rear=walk, lag=0.35, scale=0.025)


def _gait(cfg: QuadrupedCfg, motor: mdp.TrotCfg, *, goal: float, width: float, rate_cost: float) -> None:
    cfg.actions = {"motors": motor}
    policy = cfg.observations["policy"]
    policy["heading"] = FuncObservationCfg(func=heading, params={"quat": _TORSO.quaternion})
    policy["phase"] = FuncObservationCfg(func=stride_phase, params={"period": motor.period})
    cfg.metrics = {
        "forward_speed": FuncMetricCfg(func=forward_speed, params={"velocity": _TORSO.linear_velocity}),
        "lateral_speed": FuncMetricCfg(func=lateral_speed, params={"velocity": _TORSO.linear_velocity}),
        "torso_height": FuncMetricCfg(func=body_height, params={"position": _TORSO.position}),
        "upright": FuncMetricCfg(func=upright, params={"quat": _TORSO.quaternion}),
    }
    motion = {"quat": _TORSO.quaternion, "velocity": _TORSO.linear_velocity, "goal": goal}
    cfg.rewards = {
        "track_speed": FuncRewardCfg(func=mdp.track_speed, weight=1 / _DT, params={**motion, "width": width}),
        "smooth": FuncRewardCfg(func=action_rate_reward, weight=-rate_cost / _DT, params={"action_name": "motors"}),
    }


def _flat_ground(goal: float, motor: mdp.TrotCfg, *, width: float) -> QuadrupedCfg:
    cfg = _base("quadruped_walk.xml")
    _gait(cfg, motor, goal=goal, width=width, rate_cost=0.01)
    cfg.events["heading_reset"] = FuncEventCfg(
        mode="sim_reset",
        func=mdp.reset_heading,
        params={"rotation": BodySelector(entity=None, names="torso").write.quaternion, "span": 0.52},
    )
    return cfg


def _fetch() -> ControlSuiteCfg:
    cfg = _base("quadruped_fetch.xml")
    cfg.max_episode_seconds = 20.0
    ball = LinkSelector(entity=None, names="ball")
    target = GeomSelector(entity=None, names="target_marker")
    torso = BodySelector(entity=None, names="torso")
    motor = fetch.PushCfg(
        clip=True,
        torso=_TORSO,
        ball=ball,
        target=target,
        period=19,
        preload=-0.04,
        lift=1.11,
        lag=0.89,
        extension=0.28,
        translation=0.15,
        turn=0.07,
    )
    cfg.actions = {"motors": motor}
    policy = cfg.observations["policy"]
    frame = {"base_quat": _TORSO.quaternion}
    policy["velocity"] = FuncObservationCfg(
        func=body_linear_velocity_obs, params={**frame, "linear_velocity": _TORSO.linear_velocity}
    )
    policy["phase"] = FuncObservationCfg(func=stride_phase, params={"period": motor.period})
    policy["to_ball"] = FuncObservationCfg(
        func=fetch.relative_position, params={"quat": _TORSO.quaternion, "start": _TORSO.position, "end": ball.position}
    )
    policy["ball_velocity"] = FuncObservationCfg(
        func=body_linear_velocity_obs, params={**frame, "linear_velocity": ball.linear_velocity}
    )
    policy["ball_spin"] = FuncObservationCfg(
        func=body_angular_velocity_obs, params={**frame, "angular_velocity": ball.angular_velocity}
    )
    policy["to_target"] = FuncObservationCfg(
        func=fetch.relative_position, params={"quat": _TORSO.quaternion, "start": ball.position, "end": target.position}
    )
    tracking = {"point": ball.position, "target": target.position}
    hold = {"steps": round(0.2 / _DT)}
    contact = GeomPairSelector(pairs=(("torso", "ball"), ("torso_belly", "ball")))
    cfg.shared = {"stay": StayCounterCfg()}
    cfg.terminations["delivered"] = FuncTerminationCfg(func=reached, params=hold)
    cfg.events = {
        "pose": FuncEventCfg(
            mode="sim_reset",
            func=fetch.reset,
            params={
                "torso": torso.write.position,
                "rotation": torso.write.quaternion,
                "ball": BodySelector(entity=None, names="ball").write.position,
                "home": torso.default_position,
                "ball_size": GeomSelector(entity=None, names="ball").default_size,
                "extent": 3.6,
                "target": target.position,
                "clearance": 0.65,
            },
        ),
        "clear": FuncEventCfg(mode="episode_reset", func=clear_counter),
        "track": FuncEventCfg(mode="post_physics", func=track, params={**tracking, "radius": 0.4}),
    }
    cfg.metrics = {
        "ball_goal_distance": FuncMetricCfg(func=distance, params=tracking, reduce="last"),
        "touch": FuncMetricCfg(func=colliding_termination, params={"colliding": contact.colliding}, reduce="max"),
        "held_target": FuncMetricCfg(func=reached, params=hold, reduce="last"),
        "upright": FuncMetricCfg(func=upright, params={"quat": _TORSO.quaternion}),
    }
    cfg.rewards = {
        "progress": FuncRewardCfg(
            func=fetch.progress,
            weight=1 / _DT,
            params={"ball": ball.position, "target": target.position, "velocity": ball.linear_velocity},
        ),
        "delivery": FuncRewardCfg(func=reached, weight=20 / _DT, params=hold),
        "smooth": FuncRewardCfg(func=action_rate_reward, weight=-0.005 / _DT, params={"action_name": "motors"}),
    }
    return cfg


@registry.envcfg("dm-quadruped-walk")
def dm_quadruped_walk() -> ControlSuiteCfg:
    """Control the DM Control quadruped to walk forward.

    zh_CN: 控制 DM Control 四足机器人向前行走。
    """
    return _flat_ground(0.5, _walk_motor(), width=0.3)


@registry.envcfg("dm-quadruped-run")
def dm_quadruped_run() -> ControlSuiteCfg:
    """Control the DM Control quadruped to run forward.

    zh_CN: 控制 DM Control 四足机器人高速向前奔跑。
    """
    motor = mdp.TrotCfg(
        clip=True,
        period=14,
        ramp_steps=61,
        lag=0.894,
        phase_lead=0.482,
        scale=0.05,
        front=mdp.LegCycle(swing=1.157, lift=1.588, preload=0.366, yaw_offset=-0.110, extension=0.391),
        rear=mdp.LegCycle(swing=1.383, lift=2.218, preload=0.722, yaw_offset=0.366, extension=0.283),
        extend_sin=0.406,
        extend_cos=-0.754,
    )
    return _flat_ground(5.0, motor, width=1.2)


@registry.envcfg("dm-quadruped-escape")
def dm_quadruped_escape() -> ControlSuiteCfg:
    """Control the DM Control quadruped to escape from a bowl-shaped area.

    zh_CN: 控制 DM Control 四足机器人逃离碗形区域。
    """
    cfg = _base("quadruped_escape.xml")
    cfg.max_episode_seconds = 20.0
    motor = mdp.TrotCfg(
        clip=True,
        period=15,
        ramp_steps=61,
        lag=0.8056,
        phase_lead=0.4267,
        scale=0.25,
        front=mdp.LegCycle(swing=0.491, lift=1.633, preload=-0.015, yaw_offset=-0.294, extension=0.221),
        rear=mdp.LegCycle(swing=0.849, lift=2.065, preload=0.637, yaw_offset=0.611, extension=0.148),
        extend_sin=0.6134,
        extend_cos=-0.714,
    )
    _gait(cfg, motor, goal=3.0, width=1.5, rate_cost=0.002)
    cfg.observations["policy"]["origin"] = FuncObservationCfg(func=mdp.origin, params=_FRAME)
    cfg.observations["policy"]["terrain"] = FuncObservationCfg(
        func=mdp.terrain_profile,
        params={
            **_FRAME,
            "grid": TerrainHeightQuery(selection=GeomSelector(entity=None, names="terrain")),
            "spacing": 0.55,
        },
    )
    cfg.metrics["radial_distance"] = FuncMetricCfg(
        func=mdp.radial_distance, params={"torso": _TORSO.position}, reduce="last"
    )
    cfg.terminations["escaped"] = FuncTerminationCfg(
        func=mdp.escaped, params={"torso": _TORSO.position, "radius": 30.0}
    )
    return cfg


@registry.envcfg("dm-quadruped-fetch")
def dm_quadruped_fetch() -> ControlSuiteCfg:
    """Control the DM Control quadruped to find and fetch a ball.

    zh_CN: 控制 DM Control 四足机器人寻找并取回球。
    """
    return _fetch()


registry.env("dm-quadruped-walk")(ManagerEnv)
registry.env("dm-quadruped-run")(ManagerEnv)
registry.env("dm-quadruped-escape")(ManagerEnv)
registry.env("dm-quadruped-fetch")(ManagerEnv)
