# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from motrix_env_core.manager.context import ManagerContext


def reset_finger(ctx: ManagerContext, env_ids: torch.Tensor, joints: torch.Tensor, limits: torch.Tensor) -> None:
    # Evaluate candidate poses before the single Manager reset write. Enclose the
    # fingertip capsule in a sphere and measure clearance in the spinner frame.
    samples = ctx.rand.uniform((env_ids.numel(), 8, 3))
    arm = torch.lerp(limits[:2, 0], limits[:2, 1], samples[:, :, :2])
    hinge = (samples[:, :, 2] * 2 - 1) * math.pi
    a, b = arm.unbind(-1)
    x = 0.18 * a.cos() + 0.1455 * (a + b).cos() - 0.4
    z = 0.18 * a.sin() + 0.1455 * (a + b).sin()
    local_x = x * hinge.cos() + z * hinge.sin()
    local_z = -x * hinge.sin() + z * hinge.cos()
    gap = (local_x.abs() - 0.02).square() + (local_z.abs() - 0.09).clamp_min(0).square()
    clear = gap > (0.04 + 0.0455) ** 2
    choice = clear.long().argmax(1, keepdim=True)
    poses = torch.cat((arm, hinge.unsqueeze(-1)), -1)
    joints.copy_(poses.gather(1, choice.unsqueeze(-1).expand(-1, -1, 3)).squeeze(1))
    joints[:, 0].masked_fill_(~clear.any(1), -math.pi / 2)


def reset_target(
    ctx: ManagerContext, env_ids: torch.Tensor, target: torch.Tensor, cap: torch.Tensor, center: torch.Tensor
) -> None:
    angle = (ctx.rand.uniform((env_ids.numel(),)) * 2 - 1) * math.pi
    radius = cap[:2].sum()
    target.copy_(center)
    target[:, 0].add_(radius * angle.sin())
    target[:, 2].add_(radius * angle.cos())


def tip_offset(ctx: ManagerContext, tip: torch.Tensor, spinner: torch.Tensor) -> torch.Tensor:
    return tip[:, 0, ::2] - spinner[:, ::2]


def target_offset(ctx: ManagerContext, target: torch.Tensor, spinner: torch.Tensor) -> torch.Tensor:
    return target[:, ::2] - spinner[:, ::2]


def tip_distance(ctx: ManagerContext, target: torch.Tensor, tip: torch.Tensor) -> torch.Tensor:
    return (target[:, ::2] - tip[:, 0, ::2]).norm(dim=-1)


def target_gap(
    ctx: ManagerContext,
    target: torch.Tensor,
    tip: torch.Tensor,
    radius: float,
    initial_radius: float = 0.0,
    start_step: int = 0,
    duration: int = 0,
) -> torch.Tensor:
    # Only the training signal and the matching policy input use the curriculum.
    # Metrics always measure the true task radius.
    tolerance = radius
    if duration and ctx.max_common_steps > 0:
        progress = ((ctx.common_steps - start_step) / duration).clamp(0, 1)
        tolerance = initial_radius + (radius - initial_radius) * progress
    return tip_distance(ctx, target, tip).unsqueeze(-1) - tolerance


def spin_speed(ctx: ManagerContext, velocity: torch.Tensor) -> torch.Tensor:
    return -velocity[:, 0]


def spin(ctx: ManagerContext, velocity: torch.Tensor, goal: float) -> torch.Tensor:
    return (spin_speed(ctx, velocity) / goal).clamp(0, 1).masked_fill(ctx.terminated, 0)


def on_target(ctx: ManagerContext, target: torch.Tensor, tip: torch.Tensor, radius: float) -> torch.Tensor:
    return tip_distance(ctx, target, tip) <= radius


def turn(
    ctx: ManagerContext,
    target: torch.Tensor,
    tip: torch.Tensor,
    radius: float,
    margin: float,
    initial_radius: float = 0.0,
    start_step: int = 0,
    duration: int = 0,
) -> torch.Tensor:
    gap = target_gap(ctx, target, tip, radius, initial_radius, start_step, duration).squeeze(-1).clamp_min(0)
    return torch.exp(-gap / margin).masked_fill(ctx.terminated, 0)


def approach(ctx: ManagerContext, pads: torch.Tensor, spinner: torch.Tensor, scale: float) -> torch.Tensor:
    nearest = (pads[:, :, ::2] - spinner[:, None, ::2]).norm(dim=-1).amin(-1)
    return torch.exp(-nearest / scale).masked_fill(ctx.terminated, 0)
