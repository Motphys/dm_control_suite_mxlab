"""Evaluate target tasks on the first episode of each fixed start."""

import torch

from dmcontrol_mxlab.evaluation.common import first_episode, longest_streak, streak_lengths

RADIUS_M = 0.02
HOLD_SECONDS = 1.0
POINT_HOLD_SECONDS = 0.5


def score(distance: torch.Tensor, done: torch.Tensor, dt: float, radius: float = RADIUS_M) -> dict[str, float]:
    active = first_episode(done)
    if not torch.isfinite(distance[active]).all():
        raise ValueError("Non-finite distance")
    hit = active & (distance <= radius)
    longest = longest_streak(hit)
    return {
        "at_goal": hit.float().mean().item(),
        "held": (longest >= round(HOLD_SECONDS / dt)).float().mean().item(),
        "longest_seconds": longest.float().mean().item() * dt,
        "distance_m": (distance.masked_fill(~active, 0).sum(0) / active.sum(0)).mean().item(),
        "early_end": (~active[-1]).float().mean().item(),
    }


def score_point(distance: torch.Tensor, done: torch.Tensor, success: torch.Tensor, dt: float) -> dict[str, float]:
    active = first_episode(done)
    if not torch.isfinite(distance[active]).all():
        raise ValueError("Non-finite distance")
    inside = active & (distance < RADIUS_M)
    reached = streak_lengths(inside) == round(POINT_HOLD_SECONDS / dt)
    if not torch.equal(reached, success & active) or (reached & ~done).any():
        raise ValueError("Point Mass success disagrees with measured dwell time or termination")
    completed = reached.any(0)
    steps = torch.where(completed, active.sum(0), len(distance))
    return {
        "at_goal": completed.float().mean().item(),
        "within_two": (completed & (steps * dt <= 2)).float().mean().item(),
        "completion_s": steps.float().mean().item() * dt,
        "closest_m": distance.masked_fill(~active, torch.inf).amin(0).mean().item(),
        "early_end": ((~active[-1]) & ~completed).float().mean().item(),
    }


BALL_RADIUS_M = 0.04
BALL_HOLD_SECONDS = 0.5
ARM_RMS_LIMIT_RAD_S = 0.5


def score_delivery(
    distance: torch.Tensor,
    lifted: torch.Tensor,
    reach: torch.Tensor,
    arm_speed_sq: torch.Tensor,
    done: torch.Tensor,
    terminated: torch.Tensor,
    dt: float,
) -> dict[str, float]:
    active = first_episode(done)
    if not all(torch.isfinite(signal[active]).all() for signal in (distance, lifted, reach, arm_speed_sq)):
        raise ValueError("Non-finite ball telemetry")
    raised = active & lifted.bool()
    holding = raised & (distance <= BALL_RADIUS_M)
    steps = round(BALL_HOLD_SECONDS / dt)
    streak = streak_lengths(holding)
    longest = streak.amax(0)
    # Measure from the step after first confirmed delivery through the end of episode one.
    after = torch.zeros_like(active)
    after[1:] = active[1:] & (streak[:-1] >= steps).cummax(0).values
    count = after.sum(0)
    rms = (arm_speed_sq.masked_fill(~after, 0).sum(0) / count.clamp_min(1)).sqrt()
    held_to_end = active[-1] & ~terminated[-1] & ~(after & ~holding).any(0)
    stable = held_to_end & (count >= steps) & (rms <= ARM_RMS_LIMIT_RAD_S)
    measured = rms[count > 0]
    return {
        "stable_delivery": stable.float().mean().item(),
        "at_goal": (longest >= steps).float().mean().item(),
        **({"arm_rms_rad_s": measured.mean().item()} if measured.numel() else {}),
        "occupancy": holding.float().mean().item(),
        "longest_seconds": longest.float().mean().item() * dt,
        "picked_up": (longest_streak(raised) >= round(0.2 / dt)).float().mean().item(),
        "closest_m": distance.masked_fill(~active, torch.inf).amin(0).mean().item(),
        "reach_m": reach.masked_fill(~active, torch.inf).amin(0).mean().item(),
        "early_end": (terminated & active).any(0).float().mean().item(),
    }
