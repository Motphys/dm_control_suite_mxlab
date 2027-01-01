"""Check Finger rotation and target tracking."""

from types import SimpleNamespace

import pytest
import torch
from motrix_env_core import registry
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.site import SiteSelector

from dmcontrol_mxlab.evaluation.finger import SPIN_RAD_S, score_spin
from dmcontrol_mxlab.tasks.finger import mdp


def test_spin_requires_consistent_direction_after_approach() -> None:
    speed = torch.full((30, 4), SPIN_RAD_S * 2)
    speed[:10] = 0
    speed[:, 1] *= -1
    speed[::10, 2] *= -1  # High average speed but too many reversals.
    done = torch.zeros_like(speed, dtype=torch.bool)
    done[15, 3] = True
    result = score_spin(speed, done, done, dt=0.1)
    assert result["at_goal"] == pytest.approx(0.25)
    assert result["early_end"] == pytest.approx(0.25)


@pytest.mark.integration
@pytest.mark.parametrize("task", ["dm-finger-turn-easy", "dm-finger-turn-hard"])
def test_rotor_target_and_tip_use_the_same_orbit_and_boundary(task: str) -> None:
    env = registry.make(task, num_envs=16, seed=73, headless=True)
    reads = env.sim.compile_reads(
        {
            "tip": SiteSelector(entity=None, names=("tip",)).position,
            "axis": LinkSelector(entity=None, names="spinner").position,
            "target": LinkSelector(entity=None, names="target_vis").position,
        }
    )
    with env.device_context():
        env.reset()
        reads.execute()
        target = reads["target"].clone()
        for _ in range(5):
            state = env.step(torch.full((env.num_envs, 2), 0.5))
            reads.execute()
            torch.testing.assert_close(reads["target"], target)
            tip = reads["tip"][:, 0] - reads["axis"]
            goal = target - reads["axis"]
            torch.testing.assert_close(tip.norm(dim=-1), goal.norm(dim=-1))
            torch.testing.assert_close(state.obs.policy[:, 2:4], tip[:, ::2])
            torch.testing.assert_close(state.obs.policy[:, -3:-1], goal[:, ::2])
            torch.testing.assert_close(state.metrics["step/distance"], (tip - goal).norm(dim=-1))
            assert torch.equal(state.obs.policy[:, -1] <= 0, state.metrics["step/on_target"].bool())


def test_turn_curriculum_keeps_success_and_play_at_final_tolerance() -> None:
    ctx = SimpleNamespace(max_common_steps=40, common_steps=torch.tensor(0), terminated=torch.tensor([False]))
    point = {"target": torch.tensor([[0.05, 0.0, 0.0]]), "tip": torch.zeros(1, 1, 3), "radius": 0.02}
    params = {**point, "initial_radius": 0.08, "start_step": 10, "duration": 20}
    assert not mdp.on_target(ctx, **point).item()
    assert mdp.target_gap(ctx, **params).item() < 0
    assert mdp.turn(ctx, margin=0.1, **params).item() == 1
    ctx.common_steps.fill_(20)
    assert mdp.target_gap(ctx, **params).item() == pytest.approx(0, abs=1e-7)
    ctx.common_steps.fill_(40)
    final = mdp.turn(ctx, margin=0.1, **params)
    assert final.item() < 1
    ctx.max_common_steps = 0
    ctx.common_steps.zero_()
    torch.testing.assert_close(mdp.turn(ctx, margin=0.1, **params), final)
    torch.testing.assert_close(mdp.target_gap(ctx, **params), mdp.target_gap(ctx, **point))
