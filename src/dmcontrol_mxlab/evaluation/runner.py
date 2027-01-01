"""Evaluate fixed-start APPO policies using pre-reset Manager metrics."""

from pathlib import Path

import torch
from motrix_env_core import registry

from dmcontrol_mxlab.evaluation import walker
from dmcontrol_mxlab.evaluation.cheetah import score_cheetah
from dmcontrol_mxlab.evaluation.common import load_actor
from dmcontrol_mxlab.evaluation.finger import score_spin
from dmcontrol_mxlab.evaluation.hopper import score_hop, score_stand
from dmcontrol_mxlab.evaluation.humanoid import foot_signals, score_balance, score_stride
from dmcontrol_mxlab.evaluation.lqr import TOLERANCES, score_lqr
from dmcontrol_mxlab.evaluation.quadruped import score_escape, score_fetch, score_trot, toe_signals
from dmcontrol_mxlab.evaluation.target import score, score_delivery, score_point

SIGNALS = {
    "dm-walker": ("torso_height", "forward_speed"),
    "dm-runner": ("torso_height", "forward_speed"),
    "dm-stander": ("torso_height", "forward_speed", "torso_upright"),
    "dm-quadruped-fetch": ("ball_goal_distance", "touch", "held_target", "upright"),
    "dm-quadruped-escape": ("radial_distance", "upright"),
    "dm-quadruped-run": ("torso_height", "upright", "forward_speed", "lateral_speed"),
    "dm-quadruped-walk": ("torso_height", "upright", "forward_speed", "lateral_speed"),
    "dm-humanoid-run": ("head_height", "upright", "forward_speed", "lateral_speed"),
    "dm-humanoid-walk": ("head_height", "upright", "forward_speed", "lateral_speed"),
    "dm-humanoid-stand": ("head_height", "upright", "horizontal_speed"),
    "dm-manipulator-bring-ball": ("distance", "lifted", "grasp_distance", "arm_speed_sq"),
    "dm-finger-spin": ("spin_speed",),
    "dm-finger-turn-easy": ("distance",),
    "dm-finger-turn-hard": ("distance",),
    "dm-hopper-hop": ("forward_speed", "relative_height", "upright", "foot_contact", "torso_height"),
    "dm-hopper-stand": ("forward_speed", "relative_height", "upright", "foot_contact"),
    "dm-cheetah": ("forward_speed", "torso_height", "upright"),
    "dm-reacher": ("distance",),
    "point_mass": ("distance", "held_target"),
    **{task: ("position_norm", "velocity_norm") for task in TOLERANCES},
}


@torch.no_grad()
def evaluate(
    checkpoint: Path | None, seed: int, num_envs: int, task: str, *, training_heading: bool = False
) -> dict[str, float | int | str]:
    torch.manual_seed(seed)
    overrides = None
    if training_heading:
        if task not in {"dm-quadruped-walk", "dm-quadruped-run"}:
            raise ValueError("Training heading is for flat-ground quadruped locomotion only")
        overrides = {"events": registry.make_env_config(task).events}
    env = registry.make(task, overrides, num_envs=num_envs, seed=seed, headless=True, mode="play")
    walker_reads = env.sim.compile_reads(walker.foot_signals()) if task == "dm-walker" else None
    foot_reads = None
    if task in {"dm-humanoid-walk", "dm-humanoid-run"}:
        foot_reads = env.sim.compile_reads(foot_signals())
        foot_count = 2
    elif task in {"dm-quadruped-walk", "dm-quadruped-run"}:
        foot_reads = env.sim.compile_reads(toe_signals())
        foot_count = 4
    with env.device_context():
        state = env.reset()
        result = {"task": task, "seed": seed, "num_envs": num_envs}
        if training_heading:
            result["heading_span_rad"] = env.cfg.events["heading_reset"].params["span"]
        actor = None
        if checkpoint is not None:
            actor, result["train_seed"], result["iteration"] = load_actor(env, checkpoint, task)
        actions = torch.zeros((num_envs, *env.action_space.shape))
        shape = (env.cfg.max_episode_steps, num_envs)
        values = {name: torch.empty(shape) for name in SIGNALS[task]}
        done = torch.empty(shape, dtype=torch.bool)
        terminated = torch.empty_like(done)
        samples = torch.empty((*shape, 2, 5)) if walker_reads is not None else None
        if foot_reads is not None:
            feet = torch.empty((*shape, foot_count, 3))
            contact = torch.empty((*shape, foot_count), dtype=torch.bool)
        for step in range(env.cfg.max_episode_steps):
            if actor is not None:
                actions = actor.mean(state.obs.policy)
            state = env.step(actions)
            for name, history in values.items():
                history[step].copy_(state.metrics[f"step/{name}"])
            if walker_reads is not None:
                samples[step].copy_(walker.foot_sample(walker_reads))
            elif foot_reads is not None:
                foot_reads.execute()
                feet[step].copy_(foot_reads["feet"])
                contact[step].copy_(foot_reads["contact"].view(num_envs, foot_count, -1).bool().any(-1))
            done[step].copy_(state.done)
            terminated[step].copy_(state.terminated)
        dt = env.cfg.ctrl_dt
        if task in walker.TARGET_SPEED:
            result.update(walker.score_planar(task, values, done, dt, samples))
        elif task == "dm-quadruped-fetch":
            result.update(
                score_fetch(
                    values["ball_goal_distance"],
                    values["touch"],
                    values["held_target"],
                    values["upright"],
                    done,
                    terminated,
                    dt,
                )
            )
        elif task == "dm-quadruped-escape":
            result.update(score_escape(values["radial_distance"], values["upright"], done, terminated, dt))
        elif task in {"dm-quadruped-walk", "dm-quadruped-run"}:
            result.update(
                score_trot(
                    values["torso_height"],
                    values["upright"],
                    values["forward_speed"],
                    values["lateral_speed"],
                    feet,
                    contact,
                    done,
                    terminated,
                    dt,
                    running=task == "dm-quadruped-run",
                )
            )
        elif task == "dm-hopper-stand":
            result.update(
                score_stand(
                    values["forward_speed"],
                    values["relative_height"],
                    values["upright"],
                    values["foot_contact"],
                    done,
                    terminated,
                    dt,
                )
            )
        elif task in {"dm-humanoid-walk", "dm-humanoid-run"}:
            result.update(
                score_stride(
                    values["head_height"],
                    values["upright"],
                    values["forward_speed"],
                    values["lateral_speed"],
                    feet,
                    contact,
                    done,
                    terminated,
                    dt,
                    running=task == "dm-humanoid-run",
                )
            )
        elif task == "dm-humanoid-stand":
            result.update(
                score_balance(
                    values["head_height"], values["upright"], values["horizontal_speed"], done, terminated, dt
                )
            )
        elif task == "dm-manipulator-bring-ball":
            result.update(
                score_delivery(
                    values["distance"],
                    values["lifted"],
                    values["grasp_distance"],
                    values["arm_speed_sq"],
                    done,
                    terminated,
                    dt,
                )
            )
        elif task.startswith("dm-finger-turn-"):
            radius = env.cfg.metrics["on_target"].params["radius"]
            result.update(score(values["distance"], done, dt, radius))
            result["radius_m"] = radius
            result["early_end"] = terminated.any(0).float().mean().item()
        elif task == "dm-finger-spin":
            result.update(score_spin(values["spin_speed"], done, terminated, dt))
        elif task == "dm-hopper-hop":
            result.update(
                score_hop(
                    values["forward_speed"],
                    values["relative_height"],
                    values["upright"],
                    values["foot_contact"],
                    values["torso_height"] - values["relative_height"],
                    done,
                    terminated,
                    dt,
                )
            )
        elif task == "dm-cheetah":
            result.update(
                score_cheetah(values["forward_speed"], values["torso_height"], values["upright"], done, terminated, dt)
            )
        elif task in TOLERANCES:
            result.update(score_lqr(values["position_norm"], values["velocity_norm"], done, terminated, dt, task))
        elif task == "point_mass":
            result.update(score_point(values["distance"], done, values["held_target"].bool() & terminated, dt))
        else:
            result.update(score(values["distance"], done, dt))
        return result
