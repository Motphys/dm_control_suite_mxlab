# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Ball placement, planar pushing and steering for Quadruped Fetch."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import torch
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.math.quaternion import rotate_inverse
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import SimWrite

from dmcontrol_mxlab.common.mdp.actions import MotorCfg, MotorControl
from dmcontrol_mxlab.common.mdp.observations import heading


def reset(
    ctx: ManagerContext,
    env_ids: torch.Tensor,
    torso: torch.Tensor,
    rotation: torch.Tensor,
    ball: torch.Tensor,
    home: torch.Tensor,
    ball_size: torch.Tensor,
    extent: float,
    target: torch.Tensor,
    clearance: float,
) -> None:
    n = env_ids.numel()
    torso.copy_(home)
    torso[:, :2] = (ctx.rand.uniform((n, 2)) * 2 - 1) * extent
    half_yaw = ctx.rand.uniform((n,)) * math.pi
    rotation.zero_()
    rotation[:, 2] = half_yaw.sin()
    rotation[:, 3] = half_yaw.cos()

    # Keep the ball clear of the torso and legs. A ball resting on the floor
    # must never cause the robot to be lifted during reset.
    candidates = (ctx.rand.uniform((n, 8, 2)) * 2 - 1) * extent
    clear = (candidates - torso[:, None, :2]).square().sum(-1) > 1.5**2
    clear &= (candidates - target[env_ids, None, :2]).square().sum(-1) >= clearance**2
    choice = clear.long().argmax(1, keepdim=True)
    selected = candidates.gather(1, choice.unsqueeze(-1).expand(-1, -1, 2)).squeeze(1)
    far_corner = torch.where(torso[:, :2] > 0, -extent, extent)
    ball[:, :2] = torch.where(clear.any(1, keepdim=True), selected, far_corner)
    ball[:, 2] = ball_size[0]


def relative_position(ctx: ManagerContext, quat: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    return rotate_inverse(quat, end - start)


def progress(ctx: ManagerContext, ball: torch.Tensor, target: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    direction = torch.nn.functional.normalize(target[:, :2] - ball[:, :2], dim=-1)
    return (direction * velocity[:, :2]).sum(-1).clamp(-1.5, 1.5)


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(1, keepdim=True)


def _left(v: torch.Tensor) -> torch.Tensor:
    return torch.stack((-v[:, 1], v[:, 0]), 1)


@dataclass(frozen=True)
class PushControl(MotorControl):
    phase: torch.Tensor
    mixer: torch.Tensor
    scale: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        ball = self.sim["ball"][:, :2]
        offset = ball - self.sim["torso"][:, :2]
        direction = torch.nn.functional.normalize(self.sim["target"][:, :2] - ball, dim=-1)
        front = torch.nn.functional.normalize(heading(ctx, self.sim["quat"]), dim=-1)
        steer = torch.atan2(_dot(_left(front), direction), _dot(front, direction))

        # Plan in ball-to-target coordinates. Leave lateral room for the
        # body to pass the ball when starting on the goal side.
        along = _dot(offset, direction)
        cross = _dot(offset, _left(direction))
        push = (along > 0.35) & (cross.abs() < 0.17) & (steer.abs() < 0.32)
        move = torch.where(push, along - 0.16, along - 1.08)
        bypass = (cross.abs() - 1.55).clamp_max(0) * cross.sign()
        lateral = torch.where((along < 0.62) & ~push, bypass, cross)
        speed = 1.15 * (direction * move + _left(direction) * lateral)
        speed = speed / speed.norm(dim=1, keepdim=True).clamp_min(1)
        drive = 0.65 * speed - 0.07 * self.sim["velocity"][:, :2]
        turn = 0.38 * steer - 0.04 * self.sim["spin"][:, 2:]

        # Apply corrections in body axes before limiting the gait amplitudes.
        command = torch.cat((_dot(front, drive), _dot(_left(front), drive), turn), 1)
        command = command + actions.clamp(-1, 1) * self.scale
        xy = command[:, :2]
        xy = xy / (xy.norm(dim=1, keepdim=True) / 0.62).clamp_min(1)
        yaw = xy @ self.mixer + command[:, 2:].clamp(-0.26, 0.26)
        wave = self.phase[ctx.episode_steps.remainder(self.phase.shape[0])]
        ctrl = torch.stack((yaw * wave[:, 0], wave[:, 1], wave[:, 2]), dim=-1)
        super().process(ctx, ctrl.flatten(1))


@configclass(kw_only=True)
class PushCfg(MotorCfg):
    torso: LinkSelector
    ball: LinkSelector
    target: GeomSelector
    period: int
    preload: float
    lift: float
    lag: float
    extension: float
    translation: float
    turn: float

    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        return {
            **super().simbinding,
            "torso": self.torso.position,
            "quat": self.torso.quaternion,
            "velocity": self.torso.linear_velocity,
            "spin": self.torso.angular_velocity,
            "ball": self.ball.position,
            "target": self.target.position,
        }

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, shape=(3,))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> PushControl:
        bounds = model["bounds"]
        angle = torch.arange(self.period, device=bounds.device)[:, None] * (2 * math.pi / self.period)
        sign = bounds.new_tensor([1, -1, 1, -1])
        phase = torch.stack(
            (
                angle.cos() * sign,
                self.preload + self.lift * (angle - self.lag).sin() * sign,
                torch.full_like(angle * sign, self.extension),
            ),
            1,
        )
        mixer = bounds.new_tensor([[-1, 1, 1, -1], [1, 1, -1, -1]])
        scale = bounds.new_tensor([self.translation, self.translation, self.turn])
        return PushControl(bounds, self.clip, phase, mixer, scale)
