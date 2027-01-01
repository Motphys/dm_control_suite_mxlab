"""APPO policy loading and first-episode evaluation helpers."""

from pathlib import Path

import numpy as np
import torch
import yaml
from motrix_env_core.manager.env import ManagerEnv
from motrix_rl_appo.config import NetworkCfg
from motrix_rl_appo.networks import Actor, build_actor
from numpy.core.multiarray import _reconstruct


def first_episode(done: torch.Tensor) -> torch.Tensor:
    """Include the terminal transition, excluding all successor episodes."""
    active = torch.ones_like(done)
    active[1:] = ~done[:-1].cummax(dim=0).values
    return active


def streak_lengths(mask: torch.Tensor) -> torch.Tensor:
    """Count consecutive true steps per lane, including runs from the first step."""
    ticks = torch.arange(1, mask.shape[0] + 1, device=mask.device)[:, None]
    last_miss = torch.where(mask, 0, ticks).cummax(dim=0).values
    return ticks - last_miss


def longest_streak(mask: torch.Tensor) -> torch.Tensor:
    return streak_lengths(mask).amax(dim=0)


def load_actor(env: ManagerEnv, checkpoint: Path, task: str) -> tuple[Actor, int, int]:
    config = yaml.safe_load((checkpoint.parents[1] / "task_config.yaml").read_text())
    network = NetworkCfg(**config["algo"]["actor"])
    if config["task"]["env"] != task or network.gru_hidden_dim:
        raise ValueError(f"Expected a feed-forward {task} APPO checkpoint")
    # APPO stores NumPy MT19937 state alongside its actor and critic.
    with torch.serialization.safe_globals([_reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]):
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor = build_actor(network, env.observation_spec.policy.space.shape[0], env.action_space.shape[0])
    actor.load_state_dict(weights["learner"]["actor"])
    actor.eval()
    return actor, weights["seed"], weights["iteration"]


def flight_landings(ground: torch.Tensor, dt: float) -> torch.Tensor:
    """Return landings following at least 40 ms with no supporting foot."""
    flight = streak_lengths(~ground)
    landing = torch.zeros_like(ground)
    landing[1:] = ground[1:] & (flight[:-1] >= round(0.04 / dt))
    return landing


def foot_transitions(
    feet: torch.Tensor, contact: torch.Tensor, dt: float, *, clearance: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Count one landing per sustained swing and measure motion during continuous support."""
    up = (feet[..., 2] >= clearance) & ~contact
    lifted = streak_lengths(up.flatten(1)).view_as(up) >= round(0.06 / dt)
    ticks = torch.arange(len(feet), device=feet.device)[:, None, None] + 1
    last_lift = (ticks * lifted).cummax(0).values
    last_touch = (ticks * contact).cummax(0).values
    landed = torch.zeros_like(contact)
    landed[1:] = contact[1:] & (last_lift[:-1] > last_touch[:-1])
    slip = torch.zeros_like(feet[..., 0])
    slip[1:] = (feet[1:, ..., :2] - feet[:-1, ..., :2]).norm(dim=-1) / dt
    support = torch.zeros_like(contact)
    support[1:] = contact[1:] & contact[:-1]
    return landed, slip, support
