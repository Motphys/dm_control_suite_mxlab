"""Physical scoring for target tasks and Reacher observation order."""

import pytest
import torch
from motrix_env_core import registry
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector

from dmcontrol_mxlab.evaluation.target import (
    ARM_RMS_LIMIT_RAD_S,
    BALL_HOLD_SECONDS,
    HOLD_SECONDS,
    POINT_HOLD_SECONDS,
    RADIUS_M,
    score,
    score_delivery,
    score_point,
)


def test_sustained_hit_is_contiguous_and_ends_at_reset() -> None:
    # The first lane crosses the boundary twice, the second stays in range.
    # The last lane starts a new episode after the first step.
    distance = RADIUS_M * torch.tensor([[1, 1, 1], [2, 1, 0], [1, 2, 0], [2, 2, 0]])
    done = torch.zeros_like(distance, dtype=torch.bool)
    done[0, 2] = True
    result = score(distance, done, HOLD_SECONDS / 2)
    assert result["held"] == pytest.approx(1 / 3)
    assert result["at_goal"] == pytest.approx(5 / 12)
    assert result["early_end"] == pytest.approx(1 / 3)


@pytest.mark.integration
def test_arm_inputs_and_distance_track_the_simulated_target() -> None:
    env = registry.make("dm-reacher", num_envs=16, headless=True, seed=3)
    arm = JointSelector(entity=None, names=("shoulder", "wrist"))
    reads = env.sim.compile_reads(
        {
            "position": arm.position,
            "velocity": arm.velocity,
            "finger": LinkSelector(entity=None, names="finger").position,
            "target": LinkSelector(entity=None, names="target").position,
        }
    )
    default = arm.default_position
    limits = arm.default_position_limits
    model = env.sim.compile_model((default, limits))
    with env.device_context():
        env.reset()
        reads.execute()
        lo, hi = limits.resolve(model, context="wrist limits")[1]
        wrist = reads["position"][:, 1]
        assert ((wrist >= lo) & (wrist <= hi)).all()
        for _ in range(5):
            state = env.step(torch.full((env.num_envs, 2), 0.2))
            reads.execute()
            delta = reads["target"][:, :2] - reads["finger"][:, :2]
            angles = reads["position"] - default.resolve(model, context="initial angles")
            torch.testing.assert_close(state.obs.policy, torch.cat([angles, delta, reads["velocity"]], -1))
            torch.testing.assert_close(state.metrics["step/distance"], delta.norm(dim=1))


def test_point_completion_counts_dwell_and_charges_failures_the_full_horizon() -> None:
    # The first lane succeeds, the second touches the radius boundary, and
    # the third terminates before a subsequent episode reaches the target.
    distance = RADIUS_M * torch.tensor([[0, 0, 2], [0, 1, 0], [2, 0, 0]])
    done = torch.tensor([[False, False, True], [True, False, False], [False, True, True]])
    success = torch.zeros_like(done)
    success[1, 0] = True
    success[2, 2] = True
    dt = POINT_HOLD_SECONDS / 2
    result = score_point(distance, done, success, dt)
    assert result["at_goal"] == pytest.approx(1 / 3)
    assert result["completion_s"] == pytest.approx((2 + 3 + 3) * dt / 3)
    success[1, 0] = False
    with pytest.raises(ValueError, match="dwell"):
        score_point(distance, done, success, dt)


def test_delivery_requires_the_same_held_ball_at_the_goal_for_a_continuous_interval() -> None:
    # Lane 1 throws the ball through the goal, lane 2 drops it twice and
    # lane 3 reaches after a reset. Only lane 0 completes a delivery.
    distance = torch.zeros((8, 4))
    distance[:3, 0] = 0.3
    held = torch.ones_like(distance)
    held[:, 1] = 0
    held[2::3, 2] = 0
    done = torch.zeros_like(distance, dtype=torch.bool)
    done[1, 3] = True
    result = score_delivery(distance, held, distance, torch.zeros_like(distance), done, done, dt=0.1)
    assert result["at_goal"] == pytest.approx(0.25)
    assert result["early_end"] == pytest.approx(0.25)


def test_stable_delivery_requires_quiet_uninterrupted_holding_after_arrival() -> None:
    # All five deliver. Then one shakes, one drops and recovers, one ends early
    # and the last arrives too late for a second full interval of measurements.
    distance = torch.zeros((6, 5))
    distance[:3, 4] = 0.2
    held = torch.ones_like(distance)
    held[2, 2] = 0
    speed_sq = torch.zeros_like(distance)
    speed_sq[:2] = 100  # Fast transport before the first confirmed delivery is fine.
    speed_sq[2:, 0] = ARM_RMS_LIMIT_RAD_S**2
    speed_sq[2, 1] = (3 * ARM_RMS_LIMIT_RAD_S) ** 2
    done = torch.zeros_like(distance, dtype=torch.bool)
    done[3, 3] = True
    speed_sq[4:, 3] = 100  # A new episode must not affect the measurement.
    result = score_delivery(distance, held, distance, speed_sq, done, done, dt=BALL_HOLD_SECONDS / 2)
    assert result["at_goal"] == 1
    assert result["stable_delivery"] == pytest.approx(1 / 5)
    assert result["arm_rms_rad_s"] == pytest.approx((1 + 1.5) * ARM_RMS_LIMIT_RAD_S / 5)


def test_pushing_ball_up_a_ramp_is_not_lifting() -> None:
    from dmcontrol_mxlab.tasks.manipulator.mdp import lifted

    ball = torch.tensor([[[0.0, 0, 0.12]], [[-0.5, 0, 0.12]], [[0.5, 0, 0.12]], [[0.5, 0, 0.22]]])
    contact = torch.tensor([[True], [True], [True], [False]])
    result = lifted(None, ball, contact, min_height=0.04, half_width=0.4)
    assert result.tolist() == [True, False, False, False]
