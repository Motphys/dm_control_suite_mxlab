"""Evaluate planar standing, walking and running from a fixed batch of initial conditions."""

import math

import torch
from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_core.sim.selection.link import LinkSelector

from dmcontrol_mxlab.evaluation.common import first_episode, longest_streak

FEET = LinkSelector(entity=None, names=("right_foot", "left_foot"))


# These thresholds belong to the evaluation protocol. Do not read reward
# parameters here: a change to shaping must not move the finish line.
HEIGHT_M = 1.2
TARGET_SPEED = {"dm-walker": 1.0, "dm-runner": 5.0, "dm-stander": 0.0}
MAX_DRIFT = 0.3
MAX_PITCH_DEG = 15.0


def score(
    height: torch.Tensor,
    speed: torch.Tensor,
    done: torch.Tensor,
    dt: float,
    target_speed: float,
    upright: torch.Tensor | None = None,
) -> dict[str, float]:
    """Inputs are (time, lane). Count the terminal transition but never its successor."""
    active = first_episode(done)
    if not (torch.isfinite(height[active]).all() and torch.isfinite(speed[active]).all()):
        raise ValueError("Non-finite Walker telemetry")
    tall = (height >= HEIGHT_M) & active
    if upright is None:
        on_target = tall & (speed >= target_speed)
    else:
        if not torch.isfinite(upright[active]).all():
            raise ValueError("Non-finite torso orientation")
        on_target = tall & (speed.abs() <= MAX_DRIFT) & (upright >= math.cos(math.radians(MAX_PITCH_DEG)))
    # Ignore the initial drop for diagnostics only. An upright spawn should
    # not count as a recovery if the policy immediately falls.
    skip = round(1 / dt)
    settled = tall[skip:]
    recovered = torch.zeros_like(tall[0])
    if len(settled):
        recovered = longest_streak(settled) >= skip
    lengths = active.sum(dim=0)
    result = {
        "at_goal": on_target.float().mean().item(),
        "standing": tall.float().mean().item(),
        "longest_seconds": longest_streak(on_target).float().mean().item() * dt,
        "recovered": recovered.float().mean().item(),
        "height_m": (height.masked_fill(~active, 0).sum(dim=0) / lengths).mean().item(),
        "speed_m_s": (speed.masked_fill(~active, 0).sum(dim=0) / lengths).mean().item(),
        "early_end": (lengths < len(done)).float().mean().item(),
    }
    if upright is None:
        result["fast_when_tall"] = (on_target[skip:].sum() / settled.sum().clamp_min(1)).item()
    else:
        result["abs_speed_m_s"] = (speed.abs().masked_fill(~active, 0).sum(dim=0) / lengths).mean().item()
    return result


def foot_signals() -> dict[str, SimDataQuery]:
    return {
        "position": FEET.position,
        "rotation": FEET.quaternion,
        "force": FEET.net_contact_force,
        "linear": FEET.linear_velocity,
        "angular": FEET.angular_velocity,
    }


def foot_sample(reads: ReadProgram) -> torch.Tensor:
    """Collect X, Z, absolute half-angle sine, normal force and tangential speed."""
    reads.execute()
    position = reads["position"]
    height = position[..., 2]
    # Instantaneous horizontal speed at the floor point of a planar rigid foot.
    slip = reads["linear"][..., 0] - reads["angular"][..., 1] * height
    return torch.stack(
        (position[..., 0], height, reads["rotation"][..., 1].abs(), reads["force"][..., 2], slip.abs()), -1
    )


def gait_score(feet: torch.Tensor, at_goal: torch.Tensor) -> dict[str, float]:
    """Input layout (windows, time, lanes, feet, channels). Each window lasts five seconds."""
    x, height, half_pitch, force, slip = feet.unbind(-1)
    contact = force > 10.0
    flat = contact & (half_pitch < math.sin(math.radians(12.5)))
    # Count only supported changes of leader, ignoring the crossing and repeated toe taps.
    gap = x[..., 0] - x[..., 1]
    right = (gap > 0.20) & contact[..., 0]
    left = (gap < -0.20) & contact[..., 1]
    tick = torch.arange(1, x.shape[1] + 1, device=x.device)[None, :, None]
    last_right = (right * tick).cummax(1).values
    last_left = (left * tick).cummax(1).values
    lead = (last_right - last_left).sign()
    changes = ((lead[:, 1:] * lead[:, :-1]) < 0).sum(1)
    support = contact.float().mean(1)
    flight = (~contact.any(-1)).float().mean(1)
    flat_share = flat.sum(1) / contact.sum(1).clamp_min(1)
    sliding = (slip * flat).sum(1) / flat.sum(1).clamp_min(1)
    # A capsule foot has radius 5 cm and a 10 cm half-length.
    half_cos = (1.0 - half_pitch.square()).clamp_min(0).sqrt()
    clearance = height - 0.05 - 0.20 * half_pitch * half_cos
    lifted = (clearance > 0.025).float().mean(1)
    high = (clearance > 0.23).float().mean(1)
    alternating = (changes >= 5) & (changes <= 14)
    planted = ((support >= 0.20) & (flat_share >= 0.45) & (sliding <= 0.40)).all(-1)
    swing = ((lifted >= 0.05) & (high <= 0.05)).all(-1)
    moving = at_goal.float().mean(1) >= 0.5
    walking = alternating & planted & swing & (flight <= 0.2) & moving
    return {
        "walking": walking.float().mean().item(),
        "alternating": alternating.float().mean().item(),
        "planted": planted.float().mean().item(),
        "swing": swing.float().mean().item(),
        "flight": flight.mean().item(),
        "step_rate": changes.float().mean().item() / 5,
    }


def score_planar(
    task: str,
    values: dict[str, torch.Tensor],
    done: torch.Tensor,
    dt: float,
    samples: torch.Tensor | None,
) -> dict[str, float]:
    height, speed = values["torso_height"], values["forward_speed"]
    result = score(height, speed, done, dt, TARGET_SPEED[task], values.get("torso_upright"))
    if samples is not None:
        # Foot reads on a terminal step already belong to the reset state.
        reset = done.cummax(0).values
        samples[reset] = 0
        valid = (height >= HEIGHT_M) & (speed >= TARGET_SPEED[task]) & ~reset
        window = round(5.0 / dt)
        period = slice(window - 1, -1)  # Four five-second windows covering [5, 25).
        result.update(gait_score(samples[period].unflatten(0, (-1, window)), valid[period].unflatten(0, (-1, window))))
    return result
