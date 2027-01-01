"""Alternation needs a real transfer of support, not just forward motion."""

import math

import pytest
import torch

from dmcontrol_mxlab.evaluation.walker import gait_score


def steps(samples_per_step: int = 20) -> torch.Tensor:
    # Ten alternating single-support phases in one five-second window.
    frames = torch.arange(10 * samples_per_step)[:, None]
    support = (frames // samples_per_step) % 2 == torch.arange(2)
    signal = torch.zeros((len(frames), 2, 5))
    signal[..., 0] = torch.where(support, 0.3, -0.3)
    signal[..., 1] = torch.where(support, 0.05, 0.15)
    signal[..., 3] = support * 100
    return signal[None, :, None]


@pytest.mark.parametrize("rate_hz", [40, 50])
def test_alternation_requires_switching_the_loaded_leading_foot(rate_hz: int) -> None:
    feet = steps(rate_hz // 2)
    moving = torch.ones(feet.shape[:3], dtype=torch.bool)
    result = gait_score(feet, moving)
    assert result["walking"] == 1.0
    assert result["step_rate"] == pytest.approx(9 / 5)
    assert gait_score(feet, ~moving)["walking"] == 0.0
    # Hopping with the right foot ahead still produces alternating force pulses.
    feet[:, :, :, 0, 0] = 0.6
    result = gait_score(feet, moving)
    assert result["alternating"] == result["walking"] == 0.0


@pytest.mark.parametrize(("channel", "value"), [(2, math.sin(math.pi / 4)), (4, 1.0), (3, 0.0)])
def test_one_tiptoeing_sliding_or_unloaded_foot_fails_only_its_own_lane(channel: int, value: float) -> None:
    feet = steps().repeat(1, 1, 2, 1, 1)
    feet[:, :, 1, 1, channel] = value
    scores = gait_score(feet, torch.ones((1, 200, 2), dtype=torch.bool))
    assert scores["walking"] == 0.5
