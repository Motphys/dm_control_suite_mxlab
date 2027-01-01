"""Evaluate APPO checkpoints or verify two complete training runs."""

import argparse
import json
from pathlib import Path

from yaml import YAMLError

from dmcontrol_mxlab.evaluation.acceptance import NUM_ENVS, PRIMARY_SEED, assess, quality
from dmcontrol_mxlab.evaluation.runner import SIGNALS, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m dmcontrol_mxlab.evaluation", description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task", choices=sorted(SIGNALS))
    mode.add_argument("--verify", type=Path, nargs=2, metavar=("RUN", "REPEAT"), help="Verify two run directories")
    parser.add_argument("checkpoints", type=Path, nargs="*", help="APPO checkpoints from the selected task")
    parser.add_argument(
        "--training-heading", action="store_true", help="Apply training yaw on flat-ground quadruped tasks"
    )
    parser.add_argument("--zero", action="store_true", help="Evaluate zero actions instead of a checkpoint")
    parser.add_argument("--seed", type=int, help=f"Evaluation seed (default: {PRIMARY_SEED})")
    parser.add_argument("--num-envs", type=int, help=f"Parallel environments (default: {NUM_ENVS})")
    args = parser.parse_args()
    if args.verify:
        if args.zero or args.checkpoints or args.training_heading or args.seed is not None or args.num_envs is not None:
            parser.error("--verify reads existing evaluation files and takes no rollout options")
        run, repeat = args.verify
        try:
            report = assess(run, repeat / "eval.jsonl")
        except (OSError, ValueError, KeyError, YAMLError) as exc:
            parser.error(str(exc))
        summary = {
            "task": report.config["task"]["env"],
            "passed": report.passed,
            "runs": [
                {
                    "train_seed": trial.best["train_seed"],
                    "seed": trial.best["seed"],
                    "best_iteration": trial.best["iteration"],
                    "best_score": quality(trial.best),
                    "confirmed_at": trial.confirmed_at,
                    "validation_seed": trial.validation_seed,
                    "validation_confirmed_at": trial.validation_confirmed_at,
                }
                for trial in (report.primary, report.repeat)
                if trial is not None
            ],
        }
        print(json.dumps(summary, allow_nan=False))
        if not report.passed:
            raise SystemExit(1)
        return

    num_envs = NUM_ENVS if args.num_envs is None else args.num_envs
    seed = PRIMARY_SEED if args.seed is None else args.seed
    if num_envs < 1 or args.zero == bool(args.checkpoints):
        parser.error("Use positive --num-envs and supply either --zero or checkpoints")
    if args.training_heading and args.task not in {"dm-quadruped-walk", "dm-quadruped-run"}:
        parser.error("--training-heading is only valid for dm-quadruped-walk and dm-quadruped-run")
    for checkpoint in args.checkpoints or [None]:
        row = evaluate(checkpoint, seed, num_envs, args.task, training_heading=args.training_heading)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
