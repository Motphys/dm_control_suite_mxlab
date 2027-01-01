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
from motrix_env_core.mdp.observations import body_joint_pos_rel_obs, body_joint_vel_obs
from motrix_env_core.mdp.rewards import alive_reward
from motrix_env_core.sim.selection.joint import JointSelector

from dmcontrol_mxlab.common.env_cfg import QPOS, QVEL, ControlSuiteCfg, conditions
from dmcontrol_mxlab.common.mdp.actions import MOTORS, MotorCfg
from dmcontrol_mxlab.common.mdp.terminations import exceeds_limit
from dmcontrol_mxlab.common.scene import ControlSuiteSceneCfg
from dmcontrol_mxlab.tasks.lqr import mdp


def _lqr(
    model: str,
    count: int,
    radius: float,
    control_cost: float,
    velocity_cost: float,
    pos_limit: float,
    vel_limit: float,
    pos_tol: float,
    vel_tol: float,
) -> ControlSuiteCfg:
    dt = 0.02
    state = {"position": QPOS, "velocity": QVEL}
    goal = {**state, "pos_tol": pos_tol, "vel_tol": vel_tol}
    joints = JointSelector(entity=None, names=tuple(f"q{i}" for i in range(count)))
    rewards = {
        "alive": FuncRewardCfg(func=alive_reward, weight=1 / dt),
        "position": FuncRewardCfg(func=mdp.quadratic_cost, weight=-1 / dt, params={"value": QPOS}),
        "velocity": FuncRewardCfg(func=mdp.quadratic_cost, weight=-velocity_cost / dt, params={"value": QVEL}),
        "control": FuncRewardCfg(func=mdp.quadratic_cost, weight=-control_cost / dt, params={"value": MOTORS.ctrl}),
    }
    metrics = {
        "position_norm": FuncMetricCfg(func=mdp.magnitude, params={"value": QPOS}),
        "velocity_norm": FuncMetricCfg(func=mdp.magnitude, params={"value": QVEL}),
        "success": FuncMetricCfg(func=mdp.success, params=goal, reduce="last"),
    }
    limits = conditions(
        position_limit=FuncTerminationCfg(func=exceeds_limit, params={"value": QPOS, "limit": pos_limit}),
        speed_limit=FuncTerminationCfg(
            func=mdp.excessive_speed, params={"velocity": QVEL, "limit": vel_limit, "start_step": round(0.2 / dt)}
        ),
    )
    return ControlSuiteCfg(
        scene=ControlSuiteSceneCfg(file=str(Path(__file__).with_name(model))),
        sim=SimCfg(dt=0.01),
        ctrl_dt=dt,
        max_episode_seconds=5.0,
        actions={"motors": MotorCfg(clip=True)},
        observations={
            "policy": {
                "joint_position": FuncObservationCfg(
                    func=body_joint_pos_rel_obs,
                    params={"joint_pos": joints.position, "defaults": joints.default_position},
                ),
                "joint_velocity": FuncObservationCfg(func=body_joint_vel_obs, params={"dof_vel": joints.velocity}),
            }
        },
        rewards=rewards,
        metrics=metrics,
        terminations=limits,
        events={
            "pose": FuncEventCfg(
                mode="sim_reset", func=mdp.reset, params={"position": joints.write.position, "radius": radius}
            )
        },
    )


@registry.envcfg("dm-lqr-2-1")
def dm_lqr_2_1() -> ControlSuiteCfg:
    """Stabilize a linear system with two masses and one actuator.

    zh_CN: 稳定由一个执行器驱动的双质块系统。
    """
    return _lqr(
        "lqr_2_1.xml",
        count=2,
        radius=0.8,
        control_cost=0.15,
        velocity_cost=0.15,
        pos_limit=1.15,
        vel_limit=6.0,
        pos_tol=0.04,
        vel_tol=0.03,
    )


@registry.envcfg("dm-lqr-6-2")
def dm_lqr_6_2() -> ControlSuiteCfg:
    """Stabilize a linear system with six masses and two actuators.

    zh_CN: 稳定由两个执行器驱动的六质块系统。
    """
    return _lqr(
        "lqr_6_2.xml",
        count=6,
        radius=1.0,
        control_cost=0.1,
        velocity_cost=0.08,
        pos_limit=1.2,
        vel_limit=8.0,
        pos_tol=0.1,
        vel_tol=0.06,
    )


registry.env("dm-lqr-2-1")(ManagerEnv)
registry.env("dm-lqr-6-2")(ManagerEnv)
