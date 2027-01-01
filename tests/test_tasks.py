# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Exercise the installed plugin against the MotrixSim backend."""

from pathlib import Path

import pytest
import torch
from motrix_env_core import registry
from motrix_env_core.manager.env import ManagerEnv
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector

pytestmark = pytest.mark.integration
TASKS = Path(__file__).resolve().parents[1] / "configs" / "task"


@pytest.mark.parametrize("env_name", sorted(path.name for path in TASKS.iterdir() if path.is_dir()))
def test_rollout_and_partial_reset(env_name: str) -> None:
    env = registry.make(env_name, num_envs=2, headless=True, seed=0)
    assert isinstance(env, ManagerEnv)
    assert env.cfg.sim_substeps * env.cfg.sim.dt == pytest.approx(env.cfg.ctrl_dt)
    with env.device_context():
        env.reset()
        actions = torch.linspace(-0.1, 0.1, 2 * env.action_space.shape[0]).reshape(2, -1)
        for _ in range(5):
            state = env.step(actions)
            assert state.obs.policy.shape == (2, *env.observation_spec.policy.space.shape)
            assert state.reward.shape == state.terminated.shape == state.truncated.shape == (2,)
            assert torch.isfinite(state.obs.policy).all()
            assert torch.isfinite(state.reward).all()
            for key, value in state.metrics.items():
                if key.startswith("step/"):
                    assert torch.isfinite(value).all(), key

        other_obs = state.obs.policy[0].clone()
        other_steps = state.episode_steps[0].clone()
        state = env.reset(torch.tensor([1]))
        assert state.episode_steps[1] == 0
        assert state.episode_steps[0] == other_steps
        torch.testing.assert_close(state.obs.policy[0], other_obs, rtol=0, atol=0)


def test_walker_timeout_resets_only_expired_rows() -> None:
    cfg = registry.make_env_config("dm-walker")
    env = registry.make("dm-walker", {"max_episode_seconds": 2 * cfg.ctrl_dt}, num_envs=2, headless=True, seed=0)
    with env.device_context():
        actions = torch.zeros((2, *env.action_space.shape))
        env.step(actions)
        env.reset(torch.tensor([1]))
        state = env.step(actions)
        assert not state.terminated.any()
        assert state.truncated.tolist() == [True, False]
        assert state.episode_steps.tolist() == [0, 1]


@pytest.mark.parametrize("env_name", ["dm-finger-spin", "dm-finger-turn-easy", "dm-manipulator-bring-ball"])
def test_joint_observations_preserve_declared_named_order(env_name: str) -> None:
    """Named reset channels and observations agree despite different tree orders."""
    env = registry.make(env_name, num_envs=2, headless=True)
    if env_name == "dm-manipulator-bring-ball":
        names = ("arm_root", "arm_shoulder", "arm_elbow", "arm_wrist", "finger", "fingertip", "thumb", "thumbtip")
    else:
        names = ("proximal", "distal", "hinge")
    joints = JointSelector(entity=None, names=names)
    reads = env.sim.compile_reads({"pos": joints.position, "vel": joints.velocity})
    with env.device_context():
        actions = torch.linspace(-0.2, 0.2, env.action_space.shape[0]).repeat(2, 1)
        state = env.step(actions)
        obs = state.obs.policy
        reads.execute()
        positions, velocities = reads["pos"], reads["vel"]
    if env_name == "dm-manipulator-bring-ball":
        expected_pos = torch.stack((positions.sin(), positions.cos()), dim=-1).flatten(1)
        torch.testing.assert_close(obs[:, :16], expected_pos)
        torch.testing.assert_close(obs[:, 16:24], velocities)
        torch.testing.assert_close(state.metrics["step/arm_speed_sq"], velocities[:, :4].square().mean(-1))
    else:
        default = joints.default_position
        nominal = default.resolve(env.sim.compile_model((default,)), context="finger angles")
        torch.testing.assert_close(obs[:, :2], positions[:, :2] - nominal[:2])
        torch.testing.assert_close(obs[:, 4:7], velocities)


def test_point_mass_success_needs_consecutive_steps_after_partial_reset() -> None:
    env = registry.make("point_mass", num_envs=2, headless=True)
    joints = JointSelector(entity=None, names=("point_mass_x", "point_mass_y", "target_x", "target_y"))
    writes = env.sim.compile_writes({"position": joints.write.position})
    with env.device_context():
        env.reset()
        actions = torch.zeros((2, *env.action_space.shape))
        writes.buffer("position").zero_()
        writes.execute()
        first = env.step(actions)
        assert torch.isfinite(first.reward).all()
        assert not first.done.any()
        env.reset(torch.tensor([1]))
        writes.execute()
        for _ in range(registry.make_env_config("point_mass").max_episode_steps):
            state = env.step(actions)
            if state.done.any():
                break
        assert state.terminated.tolist() == [True, False]
        assert not state.truncated.any()
        assert env.step(actions).terminated[1]


def test_fetch_starts_at_standing_height_with_ball_on_floor() -> None:
    env = registry.make("dm-quadruped-fetch", num_envs=8, headless=True)
    torso = BodySelector(entity=None, names="torso")
    ball = GeomSelector(entity=None, names="ball")
    reads = env.sim.compile_reads({"torso": torso.root.position, "ball": ball.position})
    height = torso.default_position
    size = ball.default_size
    model = env.sim.compile_model((height, size))
    env.reset()
    reads.execute()
    expected_height = height.resolve(model, context="standing pose")[2]
    radius = size.resolve(model, context="ball radius")[0]
    torch.testing.assert_close(reads["torso"][:, 2], expected_height.expand(env.num_envs))
    torch.testing.assert_close(reads["ball"][:, 2], radius.expand(env.num_envs))


@pytest.mark.parametrize("name", ["dm-finger-spin", "dm-finger-turn-easy", "dm-finger-turn-hard"])
def test_finger_starts_clear_of_spinner(name: str) -> None:
    env = registry.make(name, num_envs=32, headless=True)
    pairs = tuple(("fingertip", geom) for geom in ("cap1", "cap2", "spinner_decoration"))
    reads = env.sim.compile_reads({"contact": GeomPairSelector(pairs=pairs).colliding})
    with env.device_context():
        env.reset()
        reads.execute()
        assert not reads["contact"].any()


def test_quadruped_smoothness_uses_only_this_episodes_actions() -> None:
    env = registry.make("dm-quadruped-walk", num_envs=2, headless=True, seed=0)
    with env.device_context():
        env.reset()
        actions = torch.full((2, *env.action_space.shape), 0.25)
        initial = env.step(actions).reward_terms["smooth"].clone()
        steady = env.step(actions).reward_terms["smooth"].clone()
        assert (steady > initial).all()
        env.reset(torch.tensor([1]))
        partial = env.step(actions).reward_terms["smooth"]
        torch.testing.assert_close(partial[0], steady[0])
        torch.testing.assert_close(partial[1], initial[1])
