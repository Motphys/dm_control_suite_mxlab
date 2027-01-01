"""Four-legged motion and joint-coupling checks."""

import pytest
import torch
from motrix_env_core import registry
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.terrain import HeightFieldGrid

from dmcontrol_mxlab.evaluation.quadruped import score_escape, score_fetch, score_trot
from dmcontrol_mxlab.tasks.quadruped.mdp import terrain_profile


@pytest.mark.integration
def test_reinitialized_leg_angles_have_zero_coupling_length() -> None:
    env = registry.make("dm-quadruped-walk", num_envs=8, headless=True, seed=22)
    names = tuple(
        f"{joint}_{leg}"
        for leg in ("front_left", "front_right", "back_right", "back_left")
        for joint in ("pitch", "knee", "ankle")
    )
    reads = env.sim.compile_reads({"q": JointSelector(entity=None, names=names).position})
    with env.device_context():
        env.reset()
        env.step(torch.zeros(8, *env.action_space.shape))
        ids = torch.tensor([1, 5, 7])
        env.reset(ids)
        reads.execute()
        angles = reads["q"][ids].view(len(ids), 4, 3)
        assert angles.abs().sum() > 0
        torch.testing.assert_close(angles.sum(-1), torch.zeros_like(angles[..., 0]))


def test_walk_needs_all_four_feet_and_low_slip() -> None:
    step = torch.arange(250)
    phases = (step[:, None] + torch.tensor([0, 15, 0, 15])) % 30
    contact = (phases >= 12)[:, None, :].expand(-1, 3, -1).clone()
    contact[:, 1, 3] = True
    feet = torch.zeros(250, 3, 4, 3)
    feet[..., 2] = (~contact) * 0.16
    feet[..., 0] = ((step[:, None] - phases) * 0.01 - 0.30 * (1 - phases / 12).clamp_min(0))[:, None, :]
    feet[:, 2, :, 0] += step[:, None] * 0.02
    upright = torch.ones(250, 3)
    done = torch.zeros_like(upright, dtype=torch.bool)
    result = score_trot(
        upright * 0.55, upright, upright * 0.5, torch.zeros_like(upright), feet, contact, done, done, dt=0.02
    )
    assert result["stepping"] == pytest.approx(2 / 3)
    assert result["at_goal"] == pytest.approx(1 / 3)


def test_sprint_requires_sustained_flight_between_supports() -> None:
    step = torch.arange(250)
    phases = (step[:, None] + torch.tensor([0, 10, 0, 10])) % 20
    # All four feet swing in each lane. Only the last has a 40 ms flight.
    contact = phases[:, None, :] >= torch.tensor([10, 11, 12])[None, :, None]
    feet = torch.zeros(250, 3, 4, 3)
    feet[..., 2] = (~contact) * 0.16
    feet[..., 0] = ((step[:, None] - phases) * 0.1)[:, None, :]
    upright = torch.ones(250, 3)
    done = torch.zeros_like(upright, dtype=torch.bool)
    result = score_trot(
        upright * 0.55,
        upright,
        upright * 5,
        torch.zeros_like(upright),
        feet,
        contact,
        done,
        done,
        dt=0.02,
        running=True,
    )
    assert result["stepping"] == 1.0
    assert result["flight"] == pytest.approx(1 / 3)
    assert result["at_goal"] == pytest.approx(1 / 3)


def test_escape_counts_only_first_attempt_and_requires_balance() -> None:
    distance = torch.tensor([[8.0, 9.0, 12.0, 9.0], [30.0, 12.0, 21.0, 19.0], [4.0, 30.0, 30.0, 27.0]])
    upright = torch.ones_like(distance)
    upright[1, 1] = 0.3  # Fell on the first attempt, reached on the next.
    upright[0, 2] = 0.55  # Reached without maintaining the required posture.
    terminated = torch.tensor([[False] * 4, [True, True, False, False], [False, True, True, False]])
    done = terminated.clone()
    done[-1, 3] = True  # Timeout.
    result = score_escape(distance, upright, done, terminated, 1.0)
    assert result["at_goal"] == 0.25
    assert result["reached"] == 0.5
    assert result["early_end"] == 0.25
    assert result["completion_s"] == 2.75


def test_terrain_profile_rotates_with_heading() -> None:
    # A ramp that climbs along world X is uphill ahead when facing X,
    # and downhill on the left when facing Y.
    grid = HeightFieldGrid(
        heights=torch.arange(5, dtype=torch.float64).repeat(5, 1),
        origin=torch.full((2,), -2.0, dtype=torch.float64),
        spacing=torch.ones(2, dtype=torch.float64),
        z0=torch.zeros(1, dtype=torch.float64),
        constant=0.0,
        enabled=True,
    )
    torso = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, 3.0]])
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.5**0.5, 0.5**0.5]])
    profile = terrain_profile(None, torso, quat, grid, spacing=0.5).view(2, 4, 3)
    torch.testing.assert_close(profile[0], torch.tensor([1.5, 1.0, 0.5, 0.0])[:, None].expand(4, 3))
    torch.testing.assert_close(profile[1], torch.tensor([1.5, 1.0, 0.5]).expand(4, 3))


def test_fetch_requires_contact_and_dwell_in_the_same_episode() -> None:
    # Lane 1 has no physical contact, lane 2 only grazes the circle and
    # lane 3 succeeds after a fall. Only the first lane should score.
    distance = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.2, 0.2, 0.2, 1.0], [0.1, 0.1, 0.5, 0.2], [1.0, 1.0, 0.2, 0.1]])
    contact = torch.zeros_like(distance, dtype=torch.bool)
    contact[0, [0, 2]] = True
    contact[2, 3] = True
    held = torch.zeros_like(contact)
    held[2, :2] = True
    held[3, 3] = True
    terminated = held.clone()
    terminated[1, 3] = True
    done = terminated.clone()
    done[-1] = True
    upright = torch.ones_like(distance)
    upright[1, 3] = 0.25
    result = score_fetch(distance, contact, held, upright, done, terminated, 0.1)
    assert result["at_goal"] == 0.25
    assert result["touched"] == 0.5
    assert result["early_end"] == 0.25
    assert result["completion_s"] == pytest.approx(0.375)
