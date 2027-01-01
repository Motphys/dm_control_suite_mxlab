"""Evaluate sustained rotation separately from the instantaneous spin reward."""

import torch

from dmcontrol_mxlab.evaluation.common import first_episode

SPIN_RAD_S = 15.0


def score_spin(speed: torch.Tensor, done: torch.Tensor, terminated: torch.Tensor, dt: float) -> dict[str, float]:
    active = first_episode(done)
    if not torch.isfinite(speed[active]).all():
        raise ValueError("Non-finite rotor velocity")
    steps = round(1 / dt)
    speeds = speed.masked_fill(~active, 0)[steps:].unflatten(0, (-1, steps))
    forward = (speeds > 0).float().mean(1)
    complete = (active & ~terminated)[steps:].unflatten(0, (-1, steps)).all(1)
    passed = complete & (speeds.mean(1) >= SPIN_RAD_S) & (forward >= 0.95)
    return {
        "at_goal": passed.float().mean().item(),
        "spin_rad_s": speeds.mean().item(),
        "forward": forward.mean().item(),
        "above": (speeds >= SPIN_RAD_S).float().mean().item(),
        "early_end": (active & terminated).any(0).float().mean().item(),
    }
