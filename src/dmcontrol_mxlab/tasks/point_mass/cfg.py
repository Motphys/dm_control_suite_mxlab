# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.metrics import FuncMetricCfg
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg
from motrix_env_core.mdp.observations import body_joint_vel_obs
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector

from dmcontrol_mxlab.common.env_cfg import ControlSuiteCfg, conditions
from dmcontrol_mxlab.common.mdp.actions import MotorCfg
from dmcontrol_mxlab.common.mdp.dwell import StayCounterCfg, clear_counter, reached, track
from dmcontrol_mxlab.common.mdp.events import reset_uniform
from dmcontrol_mxlab.common.mdp.metrics import distance
from dmcontrol_mxlab.common.mdp.observations import target_delta
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.point_mass import mdp


@registry.envcfg("point_mass")
def point_mass() -> ControlSuiteCfg:
    """Move a two-dimensional point mass to a random target.

    zh_CN: 控制二维质点移动到随机目标位置。
    """
    dt = 0.02
    point = JointSelector(entity=None, names=("point_mass_x", "point_mass_y"))
    target = JointSelector(entity=None, names=("target_x", "target_y"))
    tracking = {
        "point": LinkSelector(entity=None, names="point_mass").position,
        "target": LinkSelector(entity=None, names="target").position,
    }
    goal = {"steps": round(0.5 / dt)}
    return ControlSuiteCfg(
        scene=ControlSuiteSceneCfg(file=str(Path(__file__).with_name("point_mass.xml"))),
        sim=SimCfg(dt=0.01),
        ctrl_dt=dt,
        max_episode_seconds=10.0,
        render_spacing=2.0,
        actions={"motors": MotorCfg(clip=True)},
        shared={"stay": StayCounterCfg()},
        observations={
            "policy": {
                "target_delta": FuncObservationCfg(func=target_delta, params=tracking),
                "velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": point.velocity}),
            }
        },
        metrics={
            "distance": FuncMetricCfg(func=distance, params=tracking),
            "held_target": FuncMetricCfg(func=reached, params=goal, reduce="last"),
        },
        rewards={
            "velocity_cost": FuncRewardCfg(
                func=mdp.velocity_cost,
                weight=-1 / dt,
                params={
                    **tracking,
                    "velocity": point.velocity,
                    "speed": 2.25,
                    "braking_distance": 0.4,
                },
            )
        },
        terminations=conditions(success=FuncTerminationCfg(func=reached, params=goal)),
        events={
            "point_pose": FuncEventCfg(
                mode="sim_reset",
                func=reset_uniform,
                params={"value": point.write.position, "span": 1.0},
            ),
            "target": FuncEventCfg(
                mode="sim_reset",
                func=reset_uniform,
                params={"value": target.write.position, "span": 1.5},
            ),
            "clear": FuncEventCfg(mode="episode_reset", func=clear_counter),
            "track": FuncEventCfg(mode="post_physics", func=track, params={**tracking, "radius": 0.02}),
        },
    )


registry.env("point_mass")(ManagerEnv)
