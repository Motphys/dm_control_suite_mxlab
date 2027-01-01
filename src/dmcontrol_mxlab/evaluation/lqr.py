"""Score sustained stability independently of the LQR training reward."""

import torch

from dmcontrol_mxlab.evaluation.common import first_episode

TOLERANCES = {"dm-lqr-2-1": (0.04, 0.03), "dm-lqr-6-2": (0.10, 0.06)}
HOLD_SECONDS = 1.0


def score_lqr(
    position: torch.Tensor, velocity: torch.Tensor, done: torch.Tensor, terminated: torch.Tensor, dt: float, task: str
) -> dict[str, float]:
    active = first_episode(done)
    if not (torch.isfinite(position[active]).all() and torch.isfinite(velocity[active]).all()):
        raise ValueError("Non-finite LQR telemetry")
    pos_tol, vel_tol = TOLERANCES[task]
    stable = (position <= pos_tol) & (velocity <= vel_tol) & active
    failed = (terminated & active).any(0)
    settled = stable[-round(HOLD_SECONDS / dt) :].all(0) & ~failed
    # Time to the end of the last unstable transition, charging failures the full horizon.
    ticks = torch.arange(1, len(done) + 1, device=done.device)[:, None]
    last_miss = torch.where(stable, 0, ticks).amax(0)
    settling = torch.where(settled, last_miss, len(done))
    return {
        "at_goal": settled.float().mean().item(),
        "settling_s": settling.float().mean().item() * dt,
        "stable_fraction": stable.float().mean().item(),
        "failure": failed.float().mean().item(),
    }
