"""Sustained LQR stability and the startup transient."""

from types import SimpleNamespace

import pytest
import torch

from dmcontrol_mxlab.evaluation.lqr import HOLD_SECONDS, TOLERANCES, score_lqr
from dmcontrol_mxlab.tasks.lqr.mdp import excessive_speed


def test_lqr_needs_a_stable_final_window_in_the_first_episode() -> None:
    # One lane settles, the next loses stability, a third resets before
    # settling, and the last violates the speed limit on the final step.
    task = "dm-lqr-2-1"
    p, v = TOLERANCES[task]
    position = torch.full((4, 4), p)
    velocity = torch.full_like(position, v)
    position[:2, 0] = 2 * p
    velocity[2, 1] = 2 * v
    done = torch.zeros_like(position, dtype=torch.bool)
    done[1, 2] = True
    done[-1] = True
    terminated = torch.zeros_like(done)
    terminated[1, 2] = terminated[-1, 3] = True
    dt = HOLD_SECONDS / 2
    result = score_lqr(position, velocity, done, terminated, dt, task)
    assert result["at_goal"] == pytest.approx(0.25)
    assert result["failure"] == pytest.approx(0.5)
    assert result["settling_s"] == pytest.approx(dt * (2 + 3 * 4) / 4)


def test_lqr_speed_guard_is_timed_per_episode_and_checks_both_directions() -> None:
    ctx = SimpleNamespace(episode_steps=torch.tensor([0, 2, 3, 4]))
    speed = torch.tensor([[-3, 0], [0, -3], [2, 2], [0, 3]])
    assert excessive_speed(ctx, speed, limit=2, start_step=3).tolist() == [False, True, False, True]
