"""Check Walker's physical scoring protocol independently of its reward."""

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core import registry
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector

from dmcontrol_mxlab.common.mdp.events import reset_planar
from dmcontrol_mxlab.evaluation.walker import HEIGHT_M, MAX_DRIFT, TARGET_SPEED, score
from dmcontrol_mxlab.tasks.walker import mdp


def test_score_requires_simultaneous_height_and_speed() -> None:
    high, fast = HEIGHT_M, TARGET_SPEED["dm-walker"]
    height = torch.tensor([[high], [high], [0.0], [high], [high]])
    speed = torch.tensor([[fast], [0.0], [fast], [fast], [fast]])
    result = score(
        height, speed, torch.zeros_like(height, dtype=torch.bool), dt=0.1, target_speed=TARGET_SPEED["dm-walker"]
    )
    assert result["at_goal"] == pytest.approx(3 / 5)
    assert result["standing"] == pytest.approx(4 / 5)
    assert result["longest_seconds"] == pytest.approx(0.2)


def test_score_counts_terminal_transition_and_excludes_later_episodes() -> None:
    height = torch.full((4, 2), HEIGHT_M)
    speed = torch.full((4, 2), TARGET_SPEED["dm-walker"])
    done = torch.zeros_like(speed, dtype=torch.bool)
    done[0, 0] = True
    done[-1, 1] = True
    speed[1:, 0] = 10.0
    result = score(height, speed, done, dt=0.1, target_speed=TARGET_SPEED["dm-walker"])
    assert result["at_goal"] == pytest.approx(5 / 8)
    assert result["early_end"] == pytest.approx(0.5)
    assert result["speed_m_s"] == pytest.approx(TARGET_SPEED["dm-walker"])
    assert result["longest_seconds"] == pytest.approx(0.25)


@pytest.mark.integration
def test_walker_telemetry_matches_simulator() -> None:
    env = registry.make("dm-walker", num_envs=4, headless=True, seed=23)
    reads = env.sim.compile_reads(
        {
            "torso": LinkSelector(entity=None, names="torso").position,
            "velocity": SensorSelector(names=("torso_subtreelinvel",)).values,
        }
    )
    with env.device_context():
        env.reset()
        actions = torch.linspace(-0.4, 0.4, env.action_space.shape[0]).expand(env.num_envs, -1).contiguous()
        for _ in range(4):
            state = env.step(actions)
            assert not state.done.any()
            reads.execute()
            torch.testing.assert_close(state.metrics["step/torso_height"], reads["torso"][:, 2])
            torch.testing.assert_close(state.metrics["step/forward_speed"], reads["velocity"][:, 0])


@pytest.mark.integration
@pytest.mark.parametrize("task", ["dm-walker", "dm-runner", "dm-stander"])
def test_policy_observes_height_and_signed_torso_pitch(task: str) -> None:
    env = registry.make(task, num_envs=8, headless=True, seed=17)
    reads = env.sim.compile_reads(
        {
            "pitch": JointSelector(entity=None, names=("rooty",)).position,
            "torso": LinkSelector(entity=None, names="torso").position,
        }
    )
    with env.device_context():
        state = env.reset()
        reads.execute()
        # Walker's root pitch rotates around the positive Y axis.
        pitch = reads["pitch"].flatten()
        torch.testing.assert_close(state.obs.policy[:, 0], pitch.sin())
        torch.testing.assert_close(state.obs.policy[:, 1], pitch.cos())
        torch.testing.assert_close(state.obs.policy[:, 14], reads["torso"][:, 2])
        if task == "dm-stander":
            state = env.step(torch.zeros(env.num_envs, env.action_space.shape[0]))
            reads.execute()
            torch.testing.assert_close(state.metrics["step/torso_upright"], reads["pitch"].flatten().cos())


def test_recovery_requires_a_sustained_stand_after_the_initial_drop() -> None:
    # Four valid steps after the first second. One lane holds its posture,
    # one only touches the threshold intermittently, one has already ended.
    height = HEIGHT_M * torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 0, 1], [0, 1, 1], [0, 0, 1]])
    speed = TARGET_SPEED["dm-runner"] * torch.tensor([[1, 1, 1], [1, 1, 1], [0, 0, 1], [1, 1, 1], [1, 1, 1], [0, 1, 1]])
    done = torch.zeros_like(speed, dtype=torch.bool)
    done[1, 2] = True
    result = score(height, speed, done, dt=0.5, target_speed=TARGET_SPEED["dm-runner"])
    assert result["recovered"] == pytest.approx(1 / 3)
    assert result["fast_when_tall"] == pytest.approx(2 / 4)
    assert result["at_goal"] == pytest.approx(8 / 18)


def test_runner_curriculum_uses_training_clock_and_keeps_goal_fixed() -> None:
    ctx = SimpleNamespace(
        common_steps=torch.tensor(0),
        max_common_steps=100,
        episode_steps=torch.tensor([0, 5]),
        terminated=torch.zeros(2, dtype=torch.bool),
    )
    torso = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]])
    velocity = torch.tensor([[2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    goal = dict(torso=torso, velocity=velocity, speed=4.0, height=2.0)
    quats = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(2, -1, -1)

    def reward():
        return mdp.running_reward(ctx, quats=quats, **goal, initial_speed=2.0, ramp_steps=10)

    assert mdp.at_goal(ctx, **goal).tolist() == [False, True]
    first = reward()
    ctx.common_steps.fill_(5)
    middle = reward()
    ctx.episode_steps.zero_()
    torch.testing.assert_close(reward(), middle)
    ctx.common_steps.fill_(10)
    last = reward()
    assert first[0] > middle[0] > last[0]
    assert first[1] == middle[1] == last[1]
    ctx.common_steps.fill_(20)
    torch.testing.assert_close(reward(), last)
    ctx.max_common_steps = 0
    ctx.common_steps.zero_()
    torch.testing.assert_close(reward(), last)
    assert mdp.at_goal(ctx, **goal).tolist() == [False, True]


def test_runner_speed_reward_requires_posture_and_respects_termination() -> None:
    # Same forward speed, but one lane is down, one upside down and one terminal.
    ctx = SimpleNamespace(max_common_steps=0, terminated=torch.tensor([False, False, False, True]))
    quats = torch.zeros(4, 1, 4)
    quats[:, 0, 3] = 1.0
    quats[2, 0] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    torso = torch.zeros(4, 3)
    torso[:, 2] = torch.tensor([1.0, 0.0, 1.0, 1.0])
    standing = mdp.standing_reward(ctx, quats, torso, height=1.0)
    velocity = torch.ones(4, 3)
    running = mdp.running_reward(ctx, quats, torso, velocity, height=1.0, speed=1.0, initial_speed=0.5, ramp_steps=10)
    torch.testing.assert_close(standing, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(running, standing)
    velocity[:, 0] = -1.0
    reverse = mdp.running_reward(ctx, quats, torso, velocity, height=1.0, speed=1.0, initial_speed=0.5, ramp_steps=10)
    torch.testing.assert_close(reverse, torch.zeros_like(standing))


def test_walking_rewards_require_upright_motion_and_alternate_the_support_foot() -> None:
    # The first two lanes are half a cycle apart. The others are down or terminal.
    ctx = SimpleNamespace(
        episode_steps=torch.tensor([3, 7, 3, 3]), dt=0.125, terminated=torch.tensor([False, False, False, True])
    )
    quats = torch.zeros(4, 7, 4)
    quats[:, :, 3] = 1.0
    torso = torch.zeros(4, 3)
    torso[:, 2] = torch.tensor([1.0, 1.0, 0.0, 1.0])
    velocity = torch.zeros(4, 3)
    velocity[:, 0] = torch.tensor([1.0, 2.0, 1.0, 1.0])
    pace = mdp.pace_reward(ctx, quats, torso, velocity, height=1.0, target_speed=1.0)
    assert pace[0] > pace[1] > 0
    assert not pace[2:].any()

    feet = torch.zeros(4, 2, 3)
    feet[:, :, 0] = torch.tensor([-0.25, 0.25])
    feet[:, :, 2] = 0.05
    params = dict(height=1.0, cycle=1.0, stance=0.5, clearance=0.1, target_speed=1.0)
    score = mdp.foot_tracking_reward(ctx, quats, torso, feet, **params)
    swapped = mdp.foot_tracking_reward(ctx, quats, torso, feet.flip(1), **params)
    assert score[0] > score[1] > 0
    torch.testing.assert_close(score[:2], swapped[:2].flip(0))
    assert not score[2:].any()


@pytest.mark.integration
def test_stride_phase_resets_for_selected_lanes_only() -> None:
    env = registry.make("dm-walker", num_envs=3, headless=True, seed=9)
    with env.device_context():
        first = env.reset().obs.policy[:, -2:].clone()
        actions = torch.zeros(3, env.action_space.shape[0])
        for _ in range(3):
            state = env.step(actions)
        running = state.obs.policy[:, -2:].clone()
        assert not torch.allclose(first, running)
        selected = torch.tensor([0, 2])
        phase = env.reset(selected).obs.policy[:, -2:]
        torch.testing.assert_close(phase[selected], first[selected])
        torch.testing.assert_close(phase[1], running[1])


def test_leg_observations_and_controls_switch_together_per_lane() -> None:
    # A fractional half-cycle must not be rounded to an integer on each switch.
    ctx = SimpleNamespace(episode_steps=torch.tensor([0, 2, 3, 5, 7, 8]))
    batch = len(ctx.episode_steps)
    half_cycle = 2.5
    pitch = torch.linspace(-0.6, 0.6, 7)
    quats = torch.zeros(batch, 7, 4)
    quats[..., 1], quats[..., 3] = (pitch / 2).sin(), (pitch / 2).cos()
    velocity = torch.linspace(-1, 1, 9).expand(batch, -1)
    angles = mdp.step_leg_pitch(ctx, quats, half_cycle)
    speeds = mdp.step_joint_velocity(ctx, velocity[:, 3:], half_cycle)
    first_hip = torch.tensor([1, 1, 4, 1, 1, 4])
    torch.testing.assert_close(angles[:, 0], pitch[first_hip].sin())
    torch.testing.assert_close(speeds[:, 0], velocity[0, first_hip + 2])

    # Route each observed joint velocity back to the corresponding motor.
    motors = mdp.StepControl(bounds=torch.tensor([[-1.0, 1.0]]).expand(6, -1), clip=False, half_cycle=half_cycle)
    controls = torch.empty(batch, 6)
    motors.sim["ctrl"] = controls
    actions = speeds.clone()
    motors.process(ctx, actions)
    torch.testing.assert_close(actions, speeds)
    torch.testing.assert_close(controls, velocity[:, 3:])


def test_pitch_sampling_bias_only_applies_in_training() -> None:
    # Compact reset rows deliberately have nonconsecutive source IDs.
    env_ids = torch.tensor([8, 1, 4, 7])
    draws = torch.tensor([0.125, 0.375, 0.625, 0.875])
    rand = SimpleNamespace(uniform=lambda shape: draws.reshape(shape), uniform_like=torch.zeros_like)
    ctx = SimpleNamespace(rand=rand, max_common_steps=1)
    limits = torch.tensor([[-1.0, 1.0]]).expand(9, -1)
    pose = torch.empty(4, 9)
    reset_planar(ctx, env_ids, pose, limits, random_pitch=True, negative_pitch_fraction=0.75)
    assert (pose[:, 2] < 0).tolist() == [True, True, True, False]
    ctx.max_common_steps = 0
    reset_planar(ctx, env_ids, pose, limits, random_pitch=True, negative_pitch_fraction=0.75)
    torch.testing.assert_close(pose[:, 2], (2 * draws - 1) * torch.pi)


def test_standing_score_rejects_tilt_and_drift_in_either_direction() -> None:
    height = torch.full((5, 1), HEIGHT_M)
    speed = torch.tensor([[0], [2], [-2], [0], [1]]) * MAX_DRIFT
    upright = torch.tensor([[1], [1], [1], [0], [1]], dtype=torch.float32)
    result = score(height, speed, torch.zeros_like(height, dtype=torch.bool), 0.1, 0.0, upright)
    assert result["at_goal"] == pytest.approx(2 / 5)
    assert result["longest_seconds"] == pytest.approx(0.1)
    assert result["abs_speed_m_s"] == pytest.approx(MAX_DRIFT)
