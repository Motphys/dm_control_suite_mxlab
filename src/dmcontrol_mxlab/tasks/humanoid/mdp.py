# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import SimWrite

from dmcontrol_mxlab.common.mdp.actions import MotorCfg
from dmcontrol_mxlab.common.mdp.events import reset_uniform
from dmcontrol_mxlab.common.mdp.metrics import upright
from dmcontrol_mxlab.common.mdp.rewards import forward_progress, track_velocity_xy


@dataclass(frozen=True)
class JointServo(ActionTerm):
    bounds: torch.Tensor
    limits: torch.Tensor
    scale: torch.Tensor
    kp: float
    kd: float

    def target(self, ctx: ManagerContext, actions: torch.Tensor) -> torch.Tensor:
        return self.scale * actions.clamp(-1, 1)

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        target = self.target(ctx, actions).clamp(self.limits[:, 0], self.limits[:, 1])
        control = self.kp * (target - self.sim["joint_pos"]) - self.kd * self.sim["joint_vel"]
        self.sim["ctrl"].copy_(control.clamp(self.bounds[:, 0], self.bounds[:, 1]))


@configclass(kw_only=True)
class JointServoCfg(MotorCfg):
    joints: JointSelector
    scale: float
    kp: float
    kd: float

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        return {
            **super().simbinding,
            "limits": self.joints.default_position_limits,
            "joint_pos": self.joints.position,
            "joint_vel": self.joints.velocity,
        }

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> JointServo:
        return JointServo(model["bounds"], model["limits"], model["bounds"].new_tensor(self.scale), self.kp, self.kd)


@dataclass(frozen=True)
class StrideServo(JointServo):
    reference: torch.Tensor

    def target(self, ctx: ManagerContext, actions: torch.Tensor) -> torch.Tensor:
        period = self.reference.shape[0]
        phase = ctx.episode_steps.remainder(period)
        ramp = (ctx.episode_steps / (period / 2)).clamp_max(1)
        return super().target(ctx, actions) + ramp[:, None] * self.reference[phase]


@configclass(kw_only=True)
class StrideServoCfg(JointServoCfg):
    period: int
    swing: float
    flexion: float
    arm_swing: float
    arm_scale: float
    arm_pose: tuple[float, float, float]

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> StrideServo:
        bounds = model["bounds"]
        reference = bounds.new_zeros((self.period, bounds.shape[0]))
        phase = torch.arange(self.period, device=bounds.device) * (2 * math.pi / self.period)
        # The knee axis is opposite the hip and ankle pitch axes. Share knee
        # flexion equally between hip and ankle to keep the foot level.
        for hip, side in ((5, 1), (11, -1)):
            bend = self.flexion * (side * phase.sin()).clamp_min(0).square()
            pitch = side * self.swing * phase.cos()
            reference[:, hip] = pitch - 0.5 * bend
            reference[:, hip + 1] = -bend
            reference[:, hip + 3] = -pitch - 0.5 * bend
        # Mirrored shoulder axes make a positive pitch offset move the
        # right hand forward and the left hand back.
        shoulder, pitch, elbow = self.arm_pose
        for arm, side in ((15, 1), (18, -1)):
            reference[:, arm] = side * shoulder
            reference[:, arm + 1] = side * pitch + self.arm_swing * phase.cos()
            reference[:, arm + 2] = elbow
        scale = bounds.new_full((bounds.shape[0],), self.scale)
        scale[15:] = self.arm_scale
        return StrideServo(bounds, model["limits"], scale, self.kp, self.kd, reference)


def travel(
    ctx: ManagerContext,
    head: torch.Tensor,
    quat: torch.Tensor,
    height: float,
    velocity: torch.Tensor,
    speed: float,
    width: float,
) -> torch.Tensor:
    return track_velocity_xy(posture(ctx, head, quat, height), velocity, speed, width)


def reset_base(ctx: ManagerContext, env_ids: torch.Tensor, position: torch.Tensor, height: float) -> None:
    position.zero_()
    position[:, 2] = height


def reset_velocity(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    linear: torch.Tensor,
    angular: torch.Tensor,
    velocity: torch.Tensor,
    span: float,
) -> None:
    for output in (linear, angular, velocity):
        reset_uniform(ctx, env_ids, output, span)


def horizontal_speed(ctx: ManagerContext, velocity: torch.Tensor) -> torch.Tensor:
    return velocity[:, :2].norm(dim=-1)


def posture(ctx: ManagerContext, head: torch.Tensor, quat: torch.Tensor, height: float) -> torch.Tensor:
    high = (head[:, 2] / height).clamp(0, 1).square()
    return (high * upright(ctx, quat).clamp_min(0)).masked_fill(ctx.terminated, 0)


def balance(
    ctx: ManagerContext, head: torch.Tensor, quat: torch.Tensor, height: float, velocity: torch.Tensor, scale: float
) -> torch.Tensor:
    return posture(ctx, head, quat, height) / (1 + velocity[:, :2].square().sum(-1) / scale**2)


def run(
    ctx: ManagerContext,
    head: torch.Tensor,
    quat: torch.Tensor,
    height: float,
    velocity: torch.Tensor,
    speed: float,
    width: float,
) -> torch.Tensor:
    progress = forward_progress(ctx, velocity, speed)
    return posture(ctx, head, quat, height) * progress / (1 + (velocity[:, 1] / width).square())


def support_motion(ctx: ManagerContext, velocity: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
    touching = contact.view(-1, 2, 2).bool().any(-1)
    speed_sq = velocity[..., :2].square().sum(-1)
    return speed_sq.log1p().masked_fill(~touching, 0).sum(-1)
