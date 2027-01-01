"""Checkpoint thresholds, ranking and independent verification across training seeds."""

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from dmcontrol_mxlab.evaluation.cheetah import SPEED_M_S
from dmcontrol_mxlab.evaluation.finger import SPIN_RAD_S
from dmcontrol_mxlab.evaluation.hopper import HOP_SPEED_M_S
from dmcontrol_mxlab.evaluation.lqr import TOLERANCES

NUM_ENVS = 128
PRIMARY_SEED = 8103


@dataclass(frozen=True)
class Criteria:
    minimums: dict[str, float]
    maximums: dict[str, float]
    tie_break: str
    primary: str = "at_goal"
    minimize: bool = False
    target_speed: float | None = None


CRITERIA = {
    "dm-walker": Criteria({"walking": 0.50, "at_goal": 0.50}, {}, "speed_m_s", primary="walking"),
    "dm-stander": Criteria({"at_goal": 0.50}, {}, "longest_seconds"),
    "dm-runner": Criteria({"at_goal": 0.50}, {}, "speed_m_s"),
    "dm-cheetah": Criteria({"at_goal": 0.70, "speed_m_s": SPEED_M_S}, {"flipped": 0.05}, "speed_m_s"),
    "dm-hopper-stand": Criteria({"at_goal": 0.70}, {"early_end": 0.05}, "longest_seconds"),
    "dm-hopper-hop": Criteria({"at_goal": 0.60, "speed_m_s": HOP_SPEED_M_S}, {"early_end": 0.05}, "speed_m_s"),
    "dm-finger-spin": Criteria({"at_goal": 0.60, "spin_rad_s": SPIN_RAD_S}, {"early_end": 0}, "spin_rad_s"),
    "dm-finger-turn-easy": Criteria({"at_goal": 0.70, "held": 0.90}, {"early_end": 0}, "distance_m", minimize=True),
    "dm-finger-turn-hard": Criteria({"at_goal": 0.70, "held": 0.90}, {"early_end": 0}, "distance_m", minimize=True),
    "dm-reacher": Criteria({"at_goal": 0.70, "held": 0.90}, {}, "distance_m", minimize=True),
    "point_mass": Criteria({"at_goal": 0.95}, {"completion_s": 2.5}, "completion_s", minimize=True),
    "dm-manipulator-bring-ball": Criteria(
        {"stable_delivery": 0.60}, {"early_end": 0.05}, "occupancy", primary="stable_delivery"
    ),
    "dm-humanoid-stand": Criteria({"at_goal": 0.75}, {"early_end": 0.10}, "longest_seconds"),
    "dm-humanoid-walk": Criteria({"at_goal": 0.60}, {"early_end": 0.15}, "posture"),
    "dm-humanoid-run": Criteria({"at_goal": 0.60}, {"early_end": 0.15}, "posture"),
    "dm-quadruped-fetch": Criteria({"at_goal": 0.70}, {"early_end": 0.05}, "completion_s", minimize=True),
    "dm-quadruped-escape": Criteria({"at_goal": 0.70}, {"early_end": 0.20}, "completion_s", minimize=True),
    "dm-quadruped-walk": Criteria({"at_goal": 0.70}, {"early_end": 0.05}, "speed_m_s", target_speed=0.5),
    "dm-quadruped-run": Criteria({"at_goal": 0.70}, {"early_end": 0.05}, "speed_m_s", target_speed=5.0),
    **{task: Criteria({"at_goal": 0.95}, {"failure": 0}, "settling_s", minimize=True) for task in TOLERANCES},
}


def quality(row: dict) -> float:
    return row[CRITERIA[row["task"]].primary]


def meets_goal(row: dict) -> bool:
    rule = CRITERIA[row["task"]]
    return all(row[key] >= limit for key, limit in rule.minimums.items()) and all(
        row[key] <= limit for key, limit in rule.maximums.items()
    )


def rank(row: dict) -> tuple[float, float, float]:
    """Maximize the primary score, then the original goal metric, then the tie-breaker."""
    rule = CRITERIA[row["task"]]
    tie = row[rule.tie_break]
    if rule.target_speed is not None:
        tie = -abs(tie - rule.target_speed)
    elif rule.minimize:
        tie = -tie
    return quality(row), row["at_goal"], tie


def confirmation(rows: list[dict]) -> int | None:
    """First iteration completing two consecutive passes in an ordered, gap-free trial."""
    previous = False
    for row in rows:
        passed = meets_goal(row)
        if previous and passed:
            return row["iteration"]
        previous = passed
    return None


def read_scores(path: Path, config: dict) -> list[dict]:
    """Validate a complete checkpoint series before testing consecutive passes."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda row: row["iteration"])
    if any("heading_span_rad" in row for row in rows):
        raise ValueError("Keep supplementary heading trials separate from the standard evaluation")
    task = config["task"]["env"]
    if not rows or any(
        row["task"] != task
        or row["train_seed"] != config["seed"]
        or row["seed"] != rows[0]["seed"]
        or row["num_envs"] != NUM_ENVS
        for row in rows
    ):
        raise ValueError(f"Expected one {NUM_ENVS}-lane evaluation matching the task and training seed in {path}")
    interval = config["checkpoint"]["interval"]
    if (
        not interval
        or any(r["iteration"] != i * interval for i, r in enumerate(rows, 1))
        or rows[-1]["iteration"] != config["algo"]["max_iterations"]
    ):
        raise ValueError(f"Missing or duplicate checkpoints or incorrect training budget in {path}")
    return rows


@dataclass(frozen=True)
class RunResult:
    rows: list[dict]
    best: dict
    confirmed_at: int | None
    validation_seed: int | None
    validation_confirmed_at: int | None

    @property
    def passed(self) -> bool:
        return self.confirmed_at is not None and self.validation_confirmed_at is not None


@dataclass(frozen=True)
class Assessment:
    config: dict
    primary: RunResult
    repeat: RunResult | None

    @property
    def passed(self) -> bool:
        return self.repeat is not None and self.primary.passed and self.repeat.passed


def _assess_run(scores: Path, config: dict, *, validate: bool) -> RunResult:
    rows = read_scores(scores, config)
    # Select strictly on the primary set before checking the independent starts.
    best = max(rows, key=rank)
    validation_seed = confirmed = None
    if validate:
        validation = read_scores(scores.with_name("eval-validation.jsonl"), config)
        validation_seed = validation[0]["seed"]
        if validation_seed == rows[0]["seed"]:
            raise ValueError("Use independent validation starts")
        confirmed = confirmation(validation)
    return RunResult(rows, best, confirmation(rows), validation_seed, confirmed)


def assess(run: Path, repeat: Path | None = None) -> Assessment:
    """Assess a run directory and, for full verification, a second training seed's score file."""
    config = yaml.safe_load((run / "task_config.yaml").read_text())
    primary = _assess_run(run / "eval.jsonl", config, validate=repeat is not None)
    if repeat is None:
        return Assessment(config, primary, None)
    other_config = yaml.safe_load((repeat.parent / "task_config.yaml").read_text())
    if other_config["seed"] == config["seed"] or other_config != {**config, "seed": other_config["seed"]}:
        raise ValueError("Repeat with the same training configuration, changing only the training seed")
    other = _assess_run(repeat, other_config, validate=True)
    if primary.best["seed"] != other.best["seed"] or primary.validation_seed != other.validation_seed:
        raise ValueError("Use the same primary and validation starts across training seeds")
    return Assessment(config, primary, other)
