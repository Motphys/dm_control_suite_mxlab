"""Humanoid balance and symmetric knee initialization."""

import xml.etree.ElementTree as ET

import pytest
import torch
from motrix_env_core import registry
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector

from dmcontrol_mxlab.evaluation.humanoid import DRIFT_M_S, HEAD_M, score_balance, score_stride


def test_balance_counts_only_simultaneous_success_before_reset() -> None:
    height = HEAD_M * torch.tensor([[1], [1], [1], [0], [1], [1], [1]])
    upright = torch.ones_like(height)
    upright[2] = 0
    speed = torch.zeros_like(height)
    speed[1] = 2 * DRIFT_M_S
    done = torch.zeros_like(height, dtype=torch.bool)
    done[3] = True
    score = score_balance(height, upright, speed, done, done, dt=0.1)
    assert score["at_goal"] == pytest.approx(1 / 7)
    assert score["posture"] == pytest.approx(2 / 7)
    assert score["longest_seconds"] == pytest.approx(0.1)
    assert score["early_end"] == 1


@pytest.mark.integration
def test_both_knees_can_flex_on_reset() -> None:
    env = registry.make("dm-humanoid-stand", num_envs=32, headless=True, seed=73)
    knees = JointSelector(entity=None, names=("right_knee", "left_knee"))
    reads = env.sim.compile_reads({"knees": knees.position})
    with env.device_context():
        env.reset()
        reads.execute()
        angles = reads["knees"]
        assert (angles < 0).any(dim=0).all()
        assert (angles.amax(dim=0) > angles.amin(dim=0)).all()


@pytest.mark.integration
def test_joint_servo_damps_the_joint_attached_to_each_motor() -> None:
    env = registry.make("dm-humanoid-stand", num_envs=8, headless=True, seed=35)
    motors = ET.parse(env.cfg.scene.file).findall("actuator/motor")
    joints = JointSelector(entity=None, names=tuple(m.attrib["joint"] for m in motors))
    reads = env.sim.compile_reads(
        {"q": joints.position, "v": joints.velocity, "ctrl": ActuatorSelector(entity=None).ctrl}
    )
    with env.device_context():
        env.reset()
        reads.execute()
        # At zero position error each motor should oppose its joint's velocity.
        action = reads["q"] / env.cfg.actions["motors"].scale
        velocity = reads["v"].clone()
        env.step(action)
        reads.execute()
        assert (reads["ctrl"] * velocity <= 0).all()
        assert (reads["ctrl"].abs().sum(0) > 0).all()


def test_walk_checks_contact_alternation_slip_and_the_first_episode() -> None:
    # Only the first lane walks. Others slide, shuffle, lose ground support,
    # fall, drift sideways, or keep one foot ahead throughout the episode.
    step = torch.arange(450)
    phases = (step[:, None] + torch.tensor([0, 25])) % 50
    contact = (phases >= 20)[:, None, :].expand(-1, 7, -1).clone()
    feet = torch.zeros(450, 7, 2, 3)
    feet[:, :, :, 2] = (~contact) * 0.1
    x = step[:, None] * 0.02 + 0.8 - phases * 0.02 - (1 - phases / 20).clamp_min(0)
    feet[..., 0] = x[:, None, :]
    feet[:, 1, :, 0] += step[:, None] * 0.02
    feet[:, 2, :, 2] = 0.03
    contact[:, 3, :] = False
    feet[:, 6, 0, 0] += 1.0
    done = torch.zeros(450, 7, dtype=torch.bool)
    done[80, 4] = True
    forward = torch.ones_like(done, dtype=torch.float32)
    lateral = torch.zeros_like(forward)
    lateral[:, 5] = 1.0
    result = score_stride(1.5 * forward, forward, forward, lateral, feet, contact, done, done, 0.02, running=False)
    assert result["at_goal"] == pytest.approx(1 / 7)
    assert result["early_end"] == pytest.approx(1 / 7)


def test_run_requires_repeated_flight_and_not_just_fast_walking() -> None:
    step = torch.arange(450)
    phases = (step[:, None] + torch.tensor([0, 15])) % 30
    contact = phases[:, None, :] >= torch.tensor([19, 15, 16])[None, :, None]
    feet = torch.zeros(450, 3, 2, 3)
    feet[..., 2] = (~contact) * 0.1
    feet[..., 0] = (0.1 * (step[:, None] - phases) - 3 * (1 - phases / 15).clamp_min(0))[:, None, :]
    upright = torch.ones(450, 3)
    done = torch.zeros_like(upright, dtype=torch.bool)
    result = score_stride(
        1.45 * upright, upright, 5 * upright, torch.zeros_like(upright), feet, contact, done, done, 0.02, running=True
    )
    assert result["alternating"] == 1
    assert result["flight"] == pytest.approx(1 / 3)
    assert result["at_goal"] == pytest.approx(1 / 3)
