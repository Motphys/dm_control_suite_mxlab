"""Evaluate forward progress and posture after the initial Cheetah acceleration."""

import math

import torch

from dmcontrol_mxlab.evaluation.common import first_episode

WARMUP_S = 2.0
SPEED_M_S = 8.0
HEIGHT_M = 0.45
MAX_PITCH_DEG = 45.0


def score_cheetah(
    speed: torch.Tensor,
    height: torch.Tensor,
    upright: torch.Tensor,
    done: torch.Tensor,
    terminated: torch.Tensor,
    dt: float,
) -> dict[str, float]:
    active = first_episode(done)
    if not all(torch.isfinite(signal[active]).all() for signal in (speed, height, upright)):
        raise ValueError("Non-finite Cheetah telemetry")
    window = slice(round(WARMUP_S / dt), None)
    posture = active & (height >= HEIGHT_M) & (upright >= math.cos(math.radians(MAX_PITCH_DEG)))
    on_target = posture & (speed >= SPEED_M_S)
    flipped = ((upright < 0) & active)[window].any(0) | (terminated & active).any(0)
    return {
        "at_goal": on_target[window].float().mean().item(),
        "speed_m_s": speed.masked_fill(~active, 0)[window].mean().item(),
        "posture": posture[window].float().mean().item(),
        "flipped": flipped.float().mean().item(),
        "early_end": (~active[-1]).float().mean().item(),
    }
