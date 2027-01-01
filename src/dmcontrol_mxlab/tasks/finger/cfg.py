# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.metrics import FuncMetricCfg
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.observations import body_joint_pos_rel_obs, body_joint_vel_obs
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.selection.site import SiteSelector

from dmcontrol_mxlab.common.env_cfg import ControlSuiteCfg
from dmcontrol_mxlab.common.mdp.observations import log_touch
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.finger import mdp


@configclass
class FingerCfg(ControlSuiteCfg):
    def for_play(self) -> "FingerCfg":
        return replace(self, max_episode_seconds=10.0)


def _finger(model: str, radius: float | None = None, *, narrow: bool = False) -> ControlSuiteCfg:
    dt = 0.02
    joints = JointSelector(entity=None, names=("proximal", "distal", "hinge"))
    tip = SiteSelector(entity=None, names=("tip",)).position
    spinner = LinkSelector(entity=None, names="spinner").position
    touch = SensorSelector(names=("touchtop", "touchbottom")).values
    fingers = JointSelector(entity=None, names=("proximal", "distal"))
    hinge = JointSelector(entity=None, names=("hinge",))
    obs = {
        "joint_position": FuncObservationCfg(
            func=body_joint_pos_rel_obs, params={"joint_pos": fingers.position, "defaults": fingers.default_position}
        ),
        "tip_offset": FuncObservationCfg(func=mdp.tip_offset, params={"tip": tip, "spinner": spinner}),
        "joint_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": fingers.velocity}),
        "hinge_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": hinge.velocity}),
        "touch": FuncObservationCfg(func=log_touch, params={"touch": touch}),
    }
    events = {
        "pose": FuncEventCfg(
            mode="sim_reset",
            func=mdp.reset_finger,
            params={"joints": joints.write.position, "limits": joints.default_position_limits},
        )
    }
    if radius is None:
        velocity = {"velocity": hinge.velocity}
        metrics = {"spin_speed": FuncMetricCfg(func=mdp.spin_speed, params=velocity)}
        rewards = {"spin": FuncRewardCfg(func=mdp.spin, weight=1 / dt, params={**velocity, "goal": 20.0})}
    else:
        target = LinkSelector(entity=None, names="target_vis").position
        events["target"] = FuncEventCfg(
            mode="sim_reset",
            func=mdp.reset_target,
            params={
                "target": BodySelector(entity=None, names="target_vis").write.position,
                "cap": GeomSelector(entity=None, names="cap1").default_size,
                "center": BodySelector(entity=None, names="spinner").default_position,
            },
        )
        goal = {"target": target, "tip": tip, "radius": radius}
        schedule = {"initial_radius": 0.07, "start_step": 33600, "duration": 9600} if narrow else {}
        obs["target_offset"] = FuncObservationCfg(func=mdp.target_offset, params={"target": target, "spinner": spinner})
        obs["gap"] = FuncObservationCfg(func=mdp.target_gap, params={**goal, **schedule})
        metrics = {
            "distance": FuncMetricCfg(func=mdp.tip_distance, params={"target": target, "tip": tip}),
            "on_target": FuncMetricCfg(func=mdp.on_target, params=goal),
        }
        rewards = {"turn": FuncRewardCfg(func=mdp.turn, weight=1 / dt, params={**goal, **schedule, "margin": 0.1})}
        pads = SiteSelector(entity=None, names=("touchtop", "touchbottom")).position
        rewards["approach"] = FuncRewardCfg(
            func=mdp.approach, weight=0.4 / dt, params={"pads": pads, "spinner": spinner, "scale": 0.2}
        )
    return FingerCfg(
        scene=ControlSuiteSceneCfg(file=str(Path(__file__).with_name(model))),
        sim=SimCfg(dt=0.01),
        ctrl_dt=dt,
        max_episode_seconds=10.0 if radius is None else 3.0,
        observations={"policy": obs},
        events=events,
        metrics=metrics,
        rewards=rewards,
    )


@registry.envcfg("dm-finger-spin")
def dm_finger_spin() -> ControlSuiteCfg:
    """Use the robotic finger to continuously spin a free object.

    zh_CN: 使用机械手指持续旋转自由物体。
    """
    return _finger("finger_spin.xml")


@registry.envcfg("dm-finger-turn-easy")
def dm_finger_turn_easy() -> ControlSuiteCfg:
    """Turn the finger object to a target angle with an easy tolerance.

    zh_CN: 将机械手指上的物体转到宽容差目标角度。
    """
    return _finger("finger_turn_easy.xml", radius=0.07)


@registry.envcfg("dm-finger-turn-hard")
def dm_finger_turn_hard() -> ControlSuiteCfg:
    """Turn the finger object precisely to a target angle.

    zh_CN: 将机械手指上的物体精确转到目标角度。
    """
    return _finger("finger_turn_hard.xml", radius=0.03, narrow=True)


registry.env("dm-finger-spin")(ManagerEnv)
registry.env("dm-finger-turn-easy")(ManagerEnv)
registry.env("dm-finger-turn-hard")(ManagerEnv)
