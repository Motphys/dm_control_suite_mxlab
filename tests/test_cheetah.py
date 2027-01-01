"""Check physical scoring of the Cheetah acceleration and evaluation windows."""

import pytest
import torch

from dmcontrol_mxlab.evaluation.cheetah import HEIGHT_M, SPEED_M_S, WARMUP_S, score_cheetah


def test_speed_requires_posture_on_the_same_step_and_only_the_first_episode_counts() -> None:
    dt = WARMUP_S / 2
    speed = SPEED_M_S * torch.tensor([[0, 0], [0, 0], [1, 1], [0, 1], [1, 1]])
    height = torch.full_like(speed, HEIGHT_M)
    height[2, 0] = 0
    upright = torch.ones_like(speed)
    upright[0, 0] = -1
    done = torch.zeros_like(speed, dtype=torch.bool)
    done[2, 1] = True
    score = score_cheetah(speed, height, upright, done, done, dt)
    assert score["at_goal"] == pytest.approx(2 / 6)
    assert score["flipped"] == pytest.approx(1 / 2)
    assert score["speed_m_s"] == pytest.approx(SPEED_M_S / 2)
