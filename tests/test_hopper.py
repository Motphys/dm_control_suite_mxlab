"""Check Hopper support and the observation signals used for control."""

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core import registry
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector

from dmcontrol_mxlab.evaluation.hopper import (
    DRIFT_M_S,
    HEIGHT_M,
    HOP_SPEED_M_S,
    score_hop,
    score_stand,
)
from dmcontrol_mxlab.tasks.hopper.mdp import fallen


def test_fall_uses_completed_steps_in_each_episode() -> None:
    ctx = SimpleNamespace(episode_steps=torch.tensor([1, 2, 3, 5, 0]))
    torso = torch.zeros(5, 3)
    torso[3, 2] = 1.0
    assert fallen(ctx, torso, height=0.7, start_step=3).tolist() == [False, True, True, False, False]


def test_standing_requires_support_height_and_balance_on_the_same_step() -> None:
    speed = DRIFT_M_S * torch.tensor([[0], [-2], [0], [0], [0]])
    height = HEIGHT_M * torch.tensor([[1], [1], [0], [1], [1]])
    upright = torch.tensor([[1], [1], [1], [0], [1]], dtype=torch.float32)
    touch = torch.tensor([[1], [1], [1], [1], [0]], dtype=torch.float32)
    done = torch.zeros_like(speed, dtype=torch.bool)
    result = score_stand(speed, height, upright, touch, done, done, dt=0.1)
    assert result["at_goal"] == pytest.approx(1 / 5)
    assert result["contact"] == pytest.approx(4 / 5)


@pytest.mark.integration
def test_hopper_relative_height_and_touch_follow_simulator() -> None:
    env = registry.make("dm-hopper-stand", num_envs=8, headless=True, seed=73)
    reads = env.sim.compile_reads(
        {
            "torso": LinkSelector(entity=None, names="torso").position,
            "foot": LinkSelector(entity=None, names="foot").position,
            "touch": SensorSelector(names=("touch_toe", "touch_heel")).values,
        }
    )
    with env.device_context():
        env.reset()
        seen = False
        for _ in range(40):
            state = env.step(torch.zeros(env.num_envs, env.action_space.shape[0]))
            reads.execute()
            torch.testing.assert_close(
                state.metrics["step/relative_height"], reads["torso"][:, 2] - reads["foot"][:, 2]
            )
            torch.testing.assert_close(state.obs.policy[:, -2:], reads["touch"].log1p())
            contact = (reads["touch"] > 0).any(-1)
            torch.testing.assert_close(state.metrics["step/foot_contact"].bool(), contact)
            seen |= bool(contact.any())
        assert seen


def test_hopping_requires_repeated_flight_support_and_forward_speed_in_first_episode() -> None:
    # Only lane zero completes the window. The others slide, lose contact
    # briefly, stay airborne, fall, stop moving forward, or reset mid-window.
    step = torch.arange(250)[:, None]
    contact = ((step % 25) < 8).expand(-1, 7).clone()
    contact[:, 1] = True
    contact[:, 2] = step[:, 0] % 25 > 1
    contact[:, 3] = False
    upright = torch.ones_like(contact, dtype=torch.float32)
    upright[:, 4] = 0
    speed = torch.full_like(upright, 3)
    speed[:, 5] = -3
    done = torch.zeros_like(contact)
    done[120, 6] = True
    score = score_hop(speed, torch.ones_like(speed), upright, contact, 0.1 * (~contact), done, done, dt=0.02)
    assert score["at_goal"] == pytest.approx(1 / 7)
    assert score["early_end"] == pytest.approx(1 / 7)


def test_hop_speed_is_evaluated_per_window() -> None:
    # The two scored windows differ only in forward speed.
    step = torch.arange(400)[:, None]
    contact = step % 25 < 8
    done = torch.zeros_like(contact)
    speed = torch.where(step < 250, 0.8 * HOP_SPEED_M_S, 1.3 * HOP_SPEED_M_S)
    score = score_hop(
        speed, torch.ones_like(speed), torch.ones_like(speed), contact, 0.1 * (~contact), done, done, dt=0.02
    )
    assert score["at_goal"] == 0.5
