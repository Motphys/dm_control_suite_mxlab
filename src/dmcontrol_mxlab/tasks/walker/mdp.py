# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Planar Walker observations and gait objectives."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext

from dmcontrol_mxlab.common.mdp.actions import MotorCfg, MotorControl


def torso_upright(ctx: ManagerContext, quats: torch.Tensor) -> torch.Tensor:
    return 1 - 2 * quats[:, 0, 1].square()


def _pitch(quats: torch.Tensor) -> torch.Tensor:
    # All bodies rotate about Y. Preserve the sign of the torso pitch and the
    # actual height: the cosine alone cannot distinguish leaning either way.
    y, w = quats[..., 1], quats[..., 3]
    return torch.stack((2 * y * w, 1 - 2 * y.square()), -1).flatten(1)


def torso_pitch(ctx: ManagerContext, quats: torch.Tensor) -> torch.Tensor:
    return _pitch(quats[:, :1])


def leg_pitch(ctx: ManagerContext, quats: torch.Tensor) -> torch.Tensor:
    return _pitch(quats[:, 1:])


def step_leg_pitch(ctx: ManagerContext, quats: torch.Tensor, half_cycle: float) -> torch.Tensor:
    return order_legs(leg_pitch(ctx, quats), ctx.episode_steps, half_cycle)


def at_goal(
    ctx: ManagerContext, torso: torch.Tensor, velocity: torch.Tensor, height: float, speed: float
) -> torch.Tensor:
    return (torso[:, 2] >= height) & (velocity[:, 0] >= speed)


def _posture(quats: torch.Tensor, torso: torch.Tensor, height: float) -> torch.Tensor:
    upright = 1 - quats[:, 0, 1].square()
    return (torso[:, 2] / height).clamp(0, 1).square() * upright


def standing_reward(ctx: ManagerContext, quats: torch.Tensor, torso: torch.Tensor, height: float) -> torch.Tensor:
    return _posture(quats, torso, height).masked_fill(ctx.terminated, 0)


def running_reward(
    ctx: ManagerContext,
    quats: torch.Tensor,
    torso: torch.Tensor,
    velocity: torch.Tensor,
    height: float,
    speed: float,
    initial_speed: float = 0.0,
    ramp_steps: int = 0,
) -> torch.Tensor:
    posture = _posture(quats, torso, height)
    # Training has a run budget. Play and evaluation always use the final
    # speed, independent of the age of the environment or episode.
    target = speed
    if ctx.max_common_steps > 0 and ramp_steps > 0:
        progress = (ctx.common_steps / ramp_steps).clamp(max=1.0)
        target = initial_speed + (speed - initial_speed) * progress
    move = (velocity[:, 0] / target).clamp(0, 1)
    return (posture * move).masked_fill(ctx.terminated, 0)


def order_legs(x: torch.Tensor, steps: torch.Tensor, half_cycle: float) -> torch.Tensor:
    # The first block always describes the foot assigned to land this half cycle.
    swap = steps.remainder(2 * half_cycle) >= half_cycle
    return torch.where(swap[:, None], x.roll(x.shape[1] // 2, dims=1), x)


@dataclass(frozen=True)
class StepControl(MotorControl):
    half_cycle: float

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        super().process(ctx, order_legs(actions, ctx.episode_steps, self.half_cycle))


@configclass(kw_only=True)
class StepControlCfg(MotorCfg):
    half_cycle: float

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> StepControl:
        return StepControl(bounds=model["bounds"], clip=self.clip, half_cycle=self.half_cycle)


def step_joint_velocity(ctx: ManagerContext, dof_vel: torch.Tensor, half_cycle: float) -> torch.Tensor:
    return order_legs(dof_vel, ctx.episode_steps, half_cycle)


def stride_phase(ctx: ManagerContext, half_cycle: float) -> torch.Tensor:
    angle = ctx.episode_steps.remainder(half_cycle) * (math.pi / half_cycle)
    return torch.stack((angle.sin(), angle.cos()), dim=-1)


def _foot_tracking(
    phase: torch.Tensor,
    feet: torch.Tensor,
    torso: torch.Tensor,
    pitch_y: torch.Tensor,
    stride: float,
    stance: float,
    clearance: float,
) -> torch.Tensor:
    # Opposite feet touch down half a cycle apart. During stance the target
    # moves backwards in the torso frame, keeping the sole still on the ground.
    p = torch.stack((phase, phase + 0.5), dim=-1).remainder(1.0)
    swing = ((p - stance) / (1 - stance)).clamp_min(0)
    advance = swing.square() * (3 - 2 * swing)
    lift = 16 * (swing * (1 - swing)).square()
    ref_x = 0.06 + stride * (0.5 * stance - p + advance)
    ref_z = 0.05 + clearance * lift
    dx = feet[..., 0] - torso[:, :1] - ref_x
    dz = feet[..., 2] - ref_z
    flat = torch.exp(-7 * pitch_y.square())
    return (torch.exp(-12 * dx.square() - 65 * dz.square()) * flat).mean(1)


def pace_reward(
    ctx: ManagerContext,
    quats: torch.Tensor,
    torso: torch.Tensor,
    velocity: torch.Tensor,
    height: float,
    target_speed: float,
) -> torch.Tensor:
    pace = torch.exp(-2 * (velocity[:, 0] - target_speed).square())
    return (_posture(quats, torso, height) * pace).masked_fill(ctx.terminated, 0)


def foot_tracking_reward(
    ctx: ManagerContext,
    quats: torch.Tensor,
    torso: torch.Tensor,
    feet: torch.Tensor,
    height: float,
    cycle: float,
    stance: float,
    clearance: float,
    target_speed: float,
) -> torch.Tensor:
    # Score the completed step. Foot links are the last link of each leg.
    phase = (ctx.episode_steps + 1) * (ctx.dt / cycle)
    tracking = _foot_tracking(phase, feet, torso, quats[:, 3::3, 1], target_speed * cycle, stance, clearance)
    return (_posture(quats, torso, height) * tracking).masked_fill(ctx.terminated, 0)
