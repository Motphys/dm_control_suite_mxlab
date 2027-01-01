"""Check selection and cross-seed verification independently of rendering and training."""

import json
from pathlib import Path

import pytest
import yaml

from dmcontrol_mxlab.evaluation.acceptance import NUM_ENVS, assess, meets_goal, rank


def test_walker_requires_both_gait_and_motion() -> None:
    sliding = dict(task="dm-walker", walking=0.0, at_goal=1.0, speed_m_s=2.0)
    stationary = dict(sliding, walking=1.0, at_goal=0.0)
    assert not meets_goal(sliding)
    assert not meets_goal(stationary)
    assert rank(stationary) > rank(sliding)


def test_shaking_deliveries_do_not_outrank_steady_holds() -> None:
    shaking = dict(task="dm-manipulator-bring-ball", stable_delivery=0.0, at_goal=1.0, occupancy=0.9, early_end=0.0)
    steady = dict(shaking, stable_delivery=0.9, at_goal=0.9, occupancy=0.8)
    assert not meets_goal(shaking)
    assert meets_goal(steady)
    assert rank(steady) > rank(shaking)


def test_equal_success_rates_prefer_shorter_completion() -> None:
    fast = dict(task="point_mass", at_goal=1.0, completion_s=1.0)
    assert rank(fast) > rank(dict(fast, completion_s=2.0))
    assert rank(fast) > rank(dict(fast, at_goal=0.5, completion_s=0.5))


def write_run(run: Path, train_seed: int, validation: tuple[float, ...]) -> None:
    run.mkdir(exist_ok=True)
    config = {
        "seed": train_seed,
        "task": {"env": "dm-runner"},
        "checkpoint": {"interval": 10},
        "algo": {"max_iterations": 30},
    }
    (run / "task_config.yaml").write_text(yaml.safe_dump(config))
    for filename, seed, scores in [("eval.jsonl", 1, (1.0, 0.9, 0.0)), ("eval-validation.jsonl", 2, validation)]:
        rows = [
            dict(
                task="dm-runner",
                train_seed=train_seed,
                num_envs=NUM_ENVS,
                seed=seed,
                iteration=i * 10,
                at_goal=score,
                speed_m_s=5.0,
            )
            for i, score in enumerate(scores, 1)
        ]
        (run / filename).write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))


def test_validation_confirms_without_reselecting_the_checkpoint(tmp_path: Path) -> None:
    run, repeat = tmp_path / "first", tmp_path / "second"
    write_run(run, 7, (0.0, 0.9, 1.0))
    write_run(repeat, 19, (1.0, 0.0, 1.0))
    assert not assess(run).passed
    assert not assess(run, repeat / "eval.jsonl").passed
    write_run(repeat, 19, (0.0, 0.9, 1.0))
    report = assess(run, repeat / "eval.jsonl")
    assert report.passed
    assert report.primary.best["iteration"] == 10
    assert report.primary.confirmed_at == 20
    assert report.primary.validation_confirmed_at == 30


def test_incomplete_or_reused_evidence_cannot_confirm_a_run(tmp_path: Path) -> None:
    run, repeat = tmp_path / "first", tmp_path / "second"
    write_run(run, 7, (1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="training seed"):
        assess(run, run / "eval.jsonl")
    write_run(repeat, 19, (1.0, 1.0))
    with pytest.raises(ValueError, match="budget"):
        assess(run, repeat / "eval.jsonl")
    (repeat / "eval-validation.jsonl").write_bytes((repeat / "eval.jsonl").read_bytes())
    with pytest.raises(ValueError, match="independent"):
        assess(run, repeat / "eval.jsonl")
