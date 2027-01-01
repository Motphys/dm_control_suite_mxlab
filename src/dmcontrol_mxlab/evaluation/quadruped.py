"""Evaluate locomotion against world-frame motion and actual toe contacts."""

import math

import torch
from motrix_env_core.sim.selection.geom import GeomPairSelector
from motrix_env_core.sim.selection.link import LinkSelector

from dmcontrol_mxlab.evaluation.common import first_episode, flight_landings, foot_transitions, streak_lengths


def toe_signals() -> dict:
    toes = ("toe_front_left", "toe_front_right", "toe_back_right", "toe_back_left")
    return {
        "feet": LinkSelector(entity=None, names=toes).position,
        "contact": GeomPairSelector(pairs=tuple((toe, "floor") for toe in toes)).colliding,
    }


def score_trot(
    height: torch.Tensor,
    upright: torch.Tensor,
    forward: torch.Tensor,
    lateral: torch.Tensor,
    feet: torch.Tensor,
    contact: torch.Tensor,
    done: torch.Tensor,
    terminated: torch.Tensor,
    dt: float,
    *,
    running: bool = False,
) -> dict[str, float]:
    active = first_episode(done)
    valid = active & ~terminated
    if not all(torch.isfinite(v[valid]).all() for v in (height, upright, forward, lateral, feet)):
        raise ValueError("Non-finite Quadruped gait telemetry")
    landed, slip, support = foot_transitions(feet, contact, dt, clearance=0.11)
    pose = (height >= 0.4) & (upright >= math.cos(math.radians(20)))
    # Post-step toe reads at timeout already describe the next initial state.
    period = slice(round(2 / dt) - 1, -1)

    def windows(values: torch.Tensor) -> torch.Tensor:
        return values[period].unflatten(0, (-1, round(3 / dt)))

    complete = windows(valid).all(1)
    steps = windows(landed).sum(1).amin(-1)
    drift = windows(lateral).mean(1).abs()
    speed = windows(forward).mean(1)
    stable = windows(pose).float().mean(1)
    grounded = windows(contact.any(-1)).float().mean(1)
    sliding = windows(slip.masked_fill(~support, 0)).sum((1, 3)) / windows(support).sum((1, 3)).clamp_min(1)
    if running:
        airborne = windows(flight_landings(contact.any(-1), dt)).sum(1) >= 3
        good = complete & (speed >= 4.5) & (drift <= 0.6) & (stable >= 0.85)
        success = good & (steps >= 3) & airborne & (sliding <= 1.2)
    else:
        good = complete & (speed >= 0.4) & (speed <= 0.7) & (drift <= 0.15) & (stable >= 0.9)
        success = good & (steps >= 2) & (grounded >= 0.8) & (sliding <= 0.25)

    def mean_complete(v: torch.Tensor) -> float:
        return (v.masked_fill(~complete, 0).sum() / complete.sum().clamp_min(1)).item()

    result = {
        "at_goal": success.float().mean().item(),
        "posture": (pose & valid)[period].float().mean().item(),
        "speed_m_s": mean_complete(speed),
        "drift_m_s": mean_complete(drift),
        "stepping": ((steps >= (3 if running else 2)) & complete).float().mean().item(),
        "slip_m_s": mean_complete(sliding),
        "support": mean_complete(grounded),
        "completed": complete.float().mean().item(),
        "early_end": (active & terminated).any(0).float().mean().item(),
    }
    if running:
        result["flight"] = (airborne & complete).float().mean().item()
    return result


def score_escape(
    distance: torch.Tensor, upright: torch.Tensor, done: torch.Tensor, terminated: torch.Tensor, dt: float
) -> dict[str, float]:
    """Score the first attempt only. Failures pay the entire time budget."""
    active = first_episode(done)
    if not torch.isfinite(distance[active]).all() or not torch.isfinite(upright[active]).all():
        raise ValueError("Non-finite escape telemetry")
    posture = (upright >= math.cos(math.radians(35))) & active
    stable = posture.sum(0) / active.sum(0)
    reached = (distance >= 30) & active & (upright >= 0.4)
    escaped = reached.any(0)
    success = escaped & (stable >= 0.8)
    duration = torch.where(success, active.sum(0), len(done)) * dt
    return {
        "at_goal": success.float().mean().item(),
        "reached": escaped.float().mean().item(),
        "completion_s": duration.mean().item(),
        "peak_radius_m": distance.masked_fill(~active, 0).amax(0).mean().item(),
        "posture": stable.mean().item(),
        "early_end": ((terminated & active).any(0) & ~escaped).float().mean().item(),
    }


def score_fetch(
    distance: torch.Tensor,
    contact: torch.Tensor,
    delivered: torch.Tensor,
    upright: torch.Tensor,
    done: torch.Tensor,
    terminated: torch.Tensor,
    dt: float,
) -> dict[str, float]:
    active = first_episode(done)
    if not torch.isfinite(distance[active]).all() or not torch.isfinite(upright[active]).all():
        raise ValueError("Non-finite fetch telemetry")
    reached = streak_lengths((distance < 0.4) & active) >= round(0.2 / dt)
    if not torch.equal(reached, delivered.bool() & active) or (reached & ~terminated).any():
        raise ValueError("Delivery signal disagrees with ball distance or first termination")
    touched = (contact.bool() & active).any(0)
    fell = (terminated & active & (~reached | (upright < 0.4))).any(0)
    success = touched & reached.any(0) & ~fell
    steps = torch.where(success, active.sum(0), len(done))
    return {
        "at_goal": success.float().mean().item(),
        "touched": touched.float().mean().item(),
        "completion_s": (steps * dt).mean().item(),
        "closest_m": distance.masked_fill(~active, torch.inf).amin(0).mean().item(),
        "early_end": fell.float().mean().item(),
    }
