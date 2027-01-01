"""Evaluate humanoid balance across the original full episode duration."""

import math

import torch
from motrix_env_core.sim.selection.geom import GeomPairSelector
from motrix_env_core.sim.selection.link import LinkSelector

from dmcontrol_mxlab.evaluation.common import first_episode, flight_landings, foot_transitions, longest_streak

HEAD_M = 1.4
TILT_DEG = 25.0
DRIFT_M_S = 0.3


def score_balance(
    height: torch.Tensor,
    upright: torch.Tensor,
    speed: torch.Tensor,
    done: torch.Tensor,
    terminated: torch.Tensor,
    dt: float,
) -> dict[str, float]:
    active = first_episode(done)
    if not all(torch.isfinite(v[active]).all() for v in (height, upright, speed)):
        raise ValueError("Non-finite Humanoid telemetry")
    pose = active & (height >= HEAD_M) & (upright >= math.cos(math.radians(TILT_DEG)))
    standing = pose & (speed <= DRIFT_M_S)
    return {
        "at_goal": standing.float().mean().item(),
        "longest_seconds": longest_streak(standing).float().mean().item() * dt,
        "posture": pose.float().mean().item(),
        "speed_m_s": (speed.masked_fill(~active, 0).sum(0) / active.sum(0)).mean().item(),
        "early_end": (active & terminated).any(0).float().mean().item(),
    }


def foot_signals() -> dict:
    # Two collision capsules per foot. Read actual floor contacts in the evaluator
    # rather than inferring them from the height of a potentially tilted foot.
    feet = ("right_foot", "left_foot")
    pairs = tuple((f"{side}_{foot}", "floor") for foot in feet for side in ("right", "left"))
    return {
        "feet": LinkSelector(entity=None, names=feet).position,
        "contact": GeomPairSelector(pairs=pairs).colliding,
    }


def score_stride(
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
    running: bool,
) -> dict[str, float]:
    active = first_episode(done)
    valid = active & ~terminated
    if not all(torch.isfinite(v[valid]).all() for v in (height, upright, forward, lateral, feet)):
        raise ValueError("Non-finite Humanoid gait telemetry")
    # Toe and heel may touch separately. Require an actual swing between contacts.
    landed, slip, support = foot_transitions(feet, contact, dt, clearance=0.06)
    dx = feet[..., 0, 0] - feet[..., 1, 0]
    min_height, tilt = (1.2, 40) if running else (1.3, 30)
    pose = (height >= min_height) & (upright >= math.cos(math.radians(tilt)))
    # Post-step link reads on a done step refer to the reset, so stop one tick
    # before the timeout. The first readout corresponds to t = dt.
    period = slice(round(5 / dt) - 1, -1)

    def windows(values: torch.Tensor) -> torch.Tensor:
        return values[period].unflatten(0, (-1, round(4 / dt)))

    def fraction(mask: torch.Tensor) -> torch.Tensor:
        return windows(mask).float().mean(1)

    complete = windows(valid).all(1)
    stride = windows(landed).sum(1).amin(-1)
    lead = torch.minimum(fraction(dx >= 0.12), fraction(dx <= -0.12))
    drift = windows(lateral).mean(1).abs()
    speed = windows(forward).mean(1)
    stable = fraction(pose)
    supported = fraction(contact.any(-1))
    sliding = windows(slip.masked_fill(~support, 0)).sum((1, 3)) / windows(support).sum((1, 3)).clamp_min(1)
    alternating = (stride >= 2) & (lead >= 0.15)
    if running:
        airborne = windows(flight_landings(contact.any(-1), dt)).sum(1) >= 3
        good = complete & (speed >= 4) & (drift <= 0.6) & (stable >= 0.8)
        success = good & alternating & airborne & (sliding <= 1.2)
    else:
        good = complete & (speed >= 0.8) & (speed <= 1.5) & (drift <= 0.3) & (stable >= 0.85)
        success = good & alternating & (supported >= 0.7) & (sliding <= 0.35)

    def mean_complete(v: torch.Tensor) -> float:
        return (v.masked_fill(~complete, 0).sum() / complete.sum().clamp_min(1)).item()

    result = {
        "at_goal": success.float().mean().item(),
        "posture": (pose & valid)[period].float().mean().item(),
        "speed_m_s": mean_complete(speed),
        "drift_m_s": mean_complete(drift),
        "alternating": (alternating & complete).float().mean().item(),
        "slip_m_s": mean_complete(sliding),
        "support": mean_complete(supported),
        "completed": complete.float().mean().item(),
        "early_end": (active & terminated).any(0).float().mean().item(),
    }
    if running:
        result["flight"] = (airborne & complete).float().mean().item()
    return result
