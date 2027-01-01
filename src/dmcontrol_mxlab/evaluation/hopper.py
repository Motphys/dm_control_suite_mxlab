"""Check Hopper posture and foot support independently of the shaping reward."""

import math

import torch

from dmcontrol_mxlab.evaluation.common import first_episode, longest_streak, streak_lengths

HEIGHT_M = 0.6
MAX_PITCH_DEG = 20.0
DRIFT_M_S = 0.3


def score_stand(
    speed: torch.Tensor,
    height: torch.Tensor,
    upright: torch.Tensor,
    contact: torch.Tensor,
    done: torch.Tensor,
    terminated: torch.Tensor,
    dt: float,
) -> dict[str, float]:
    active = first_episode(done)
    if not all(torch.isfinite(signal[active]).all() for signal in (speed, height, upright, contact)):
        raise ValueError("Non-finite Hopper telemetry")
    tall = active & (height >= HEIGHT_M)
    straight = upright >= math.cos(math.radians(MAX_PITCH_DEG))
    supported = active & (contact > 0)
    standing = tall & straight & supported & (speed.abs() <= DRIFT_M_S)
    return {
        "at_goal": standing.float().mean().item(),
        "longest_seconds": longest_streak(standing).float().mean().item() * dt,
        "tall": tall.float().mean().item(),
        "posture": (tall & straight).float().mean().item(),
        "contact": supported.float().mean().item(),
        "abs_speed_m_s": (speed.abs().masked_fill(~active, 0).sum(0) / active.sum(0)).mean().item(),
        "early_end": (terminated & active).any(0).float().mean().item(),
    }


# Speed at which the original task awards its full forward-motion bonus.
HOP_SPEED_M_S = 0.6
WARMUP_S = 2.0
WINDOW_S = 3.0
FLIGHT_S = 0.06


def score_hop(
    speed: torch.Tensor,
    height: torch.Tensor,
    upright: torch.Tensor,
    contact: torch.Tensor,
    foot_z: torch.Tensor,
    done: torch.Tensor,
    terminated: torch.Tensor,
    dt: float,
) -> dict[str, float]:
    active = first_episode(done)
    if not all(torch.isfinite(signal[active]).all() for signal in (speed, height, upright, contact, foot_z)):
        raise ValueError("Non-finite Hopper telemetry")
    supported = active & (contact > 0)
    airborne = active & ~supported & (foot_z >= 0.06)
    flight = streak_lengths(airborne) >= math.ceil(FLIGHT_S / dt)
    # Credit each completed flight once, even if the contact sensor flickers on landing.
    ticks = torch.arange(1, len(speed) + 1, device=speed.device)[:, None]
    last_flight = torch.where(flight, ticks, 0).cummax(0).values
    last_touch = torch.where(supported, ticks, 0).cummax(0).values
    landing = torch.zeros_like(active)
    landing[1:] = supported[1:] & (last_touch[:-1] > 0) & (last_flight[:-1] > last_touch[:-1])

    def windows(signal: torch.Tensor) -> torch.Tensor:
        return signal[round(WARMUP_S / dt) :].unflatten(0, (-1, round(WINDOW_S / dt)))

    posture = active & (height >= 0.55) & (upright >= math.cos(math.radians(45)))
    velocities = windows(speed.masked_fill(~active, 0)).mean(1)
    upright_fraction = windows(posture).float().mean(1)
    jumps = windows(landing).sum(1)
    hopping = windows(active).all(1) & (upright_fraction >= 0.8) & (jumps >= 3)
    return {
        "at_goal": (hopping & (velocities >= HOP_SPEED_M_S)).float().mean().item(),
        "speed_m_s": velocities.mean().item(),
        "posture": upright_fraction.mean().item(),
        "landings_per_s": jumps.float().mean().item() / WINDOW_S,
        "airborne": windows(airborne).float().mean().item(),
        "early_end": (terminated & active).any(0).float().mean().item(),
    }
