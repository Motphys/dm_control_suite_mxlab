"""Record a real single-lane APPO play rollout with a fixed or following camera."""

import argparse
import math
from pathlib import Path

import torch
from motrix_env_core import registry
from motrix_env_core.renderer import RecordConfig, RenderConfig, VideoRecorder
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_motrixsim_common.renderer import MotrixSimRenderer

from dmcontrol_mxlab.evaluation.common import load_actor
from dmcontrol_mxlab.evaluation.lqr import TOLERANCES
from dmcontrol_mxlab.evaluation.walker import TARGET_SPEED


@torch.no_grad()
def record(
    task: str, checkpoint: Path, output: Path, seed: int, frames: int | None = None
) -> tuple[int, int, int, int]:
    torch.manual_seed(seed)
    capture = RecordConfig(width=1280, height=720)
    env = registry.make(task, num_envs=1, mode="play", headless=True, record=capture, seed=seed)
    position = None
    points = None
    if task in {
        "dm-walker",
        "dm-runner",
        "dm-cheetah",
        "dm-hopper-hop",
        "dm-humanoid-walk",
        "dm-humanoid-run",
        "dm-quadruped-escape",
        "dm-quadruped-run",
        "dm-quadruped-walk",
    }:
        position = env.sim.compile_reads({"torso": LinkSelector(entity=None, names="torso").position})
    if task == "dm-quadruped-fetch":
        points = env.sim.compile_reads(
            {
                "torso": LinkSelector(entity=None, names="torso").position,
                "ball": LinkSelector(entity=None, names="ball").position,
                "target": GeomSelector(entity=None, names="target_marker").position,
            }
        )
    if task == "point_mass":
        points = env.sim.compile_reads(
            {name: LinkSelector(entity=None, names=name).position for name in ("point_mass", "target")}
        )
    with env.device_context():
        state = env.reset()
        actor, train_seed, iteration = load_actor(env, checkpoint, task)
        renderer = env.create_renderer(RenderConfig(headless=True, record=capture))
        if not isinstance(renderer, MotrixSimRenderer):
            raise ValueError("Tracking replay requires MotrixSim")
        # MotrixLab 0.6.0 exposes only a fixed camera via SceneCfg. Keep access
        # to the native orbit camera inside this offline rendering tool.
        camera = renderer._render.system_camera
        if task in TOLERANCES:
            camera.set_view([0.0, 0.0, 0.1], 1.65 if task == "dm-lqr-2-1" else 2.0, -74.0, 90.0)
        elif task.startswith("dm-finger-turn-"):
            camera.set_view([0.025, 0.0, 0.4], 0.72, 0.0, 90.0)
        elif task == "dm-finger-spin":
            camera.set_view([0.025, 0.0, 0.4], 0.68, -4.0, 90.0)
        elif task == "dm-reacher":
            camera.set_view([0.0, 0.035, 0.0], 0.61, -89.0, 90.0)
        elif task == "dm-humanoid-stand":
            camera.set_view([0.0, 0.0, 0.80], 2.65, -7.0, 145.0)
        elif task == "dm-hopper-stand":
            camera.set_view([0.0, 0.0, 0.63], 2.45, -9.0, 92.0)
        elif task == "dm-stander":
            # Keep the floor stationary so that lateral drift is visible.
            camera.set_view([0.0, 0.0, 0.88], 3.8, -9.0, 92.0)
        dt = env.cfg.ctrl_dt
        if frames is None:
            frames = env.cfg.max_episode_steps
        recorder = VideoRecorder(renderer, control_dt=dt, path=output, fps=round(1 / dt), num_frames=frames)
        center = None
        try:
            for frame in range(frames):
                if task == "dm-quadruped-fetch":
                    points.execute()
                    actors = torch.stack([points[name][0, :2] for name in ("torso", "ball", "target")])
                    low, high = actors.amin(0), actors.amax(0)
                    mid = (low + high) * 0.5
                    dx, dy = (high - low).tolist()
                    extent = max(4.0, 1.5 * (dy + 2.25), 0.84 * (dx + 2.25))
                    if center is None or state.done[0]:
                        center = mid
                        distance = extent
                    else:
                        center.lerp_(mid, 0.1)
                        distance += 0.1 * (extent - distance)
                    camera.set_view([*center.tolist(), 0.25], distance, -68.0, 90.0)
                elif points is not None and (frame == 0 or state.done[0]):
                    # Frame both endpoints once per episode. Keep scale and position
                    # fixed during the approach so that overshoot remains visible.
                    points.execute()
                    start, goal = points["point_mass"][0], points["target"][0]
                    center = (start + goal) * 0.5
                    dx, dy = (goal - start).abs()[:2].tolist()
                    distance = max(1.35, 1.3 * max(dy + 0.55, (dx + 0.55) * capture.height / capture.width))
                    camera.set_view(center.tolist(), distance, -89.0, 90.0)
                if task == "dm-manipulator-bring-ball":
                    # Frame the entire arm at reset and then the work surface.
                    f = min(frame * dt, 1.0)
                    zoom = f * f * (3 - 2 * f)
                    camera.set_view([0.0, 0.0, 0.46 - 0.14 * zoom], 1.35 - 0.5 * zoom, 0.0, 90.0)
                if position is not None:
                    position.execute()
                    x = float(position["torso"][0, 0])
                    if task == "dm-quadruped-escape":
                        # Keep the terrain origin close to the camera. MotrixSim 1.1
                        # culls the entire height field at distant camera positions.
                        torso = position["torso"][0]
                        if center is None or state.done[0]:
                            center = torso.clone()
                        else:
                            center.lerp_(torso, 0.3)
                        radius = math.hypot(float(center[0]), float(center[1]))
                        turn = min(1.0, max(0.0, (radius - 10) / 10))
                        angle = 105 - 91 * turn * turn * (3 - 2 * turn)
                        distance = 4.8 + 0.067 * max(radius - 18, 0) ** 2
                        camera.set_view(center.tolist(), distance, -32.0 - 5 * turn, angle)
                    elif task in {"dm-quadruped-walk", "dm-quadruped-run"}:
                        y = float(position["torso"][0, 1])
                        camera.set_view([x + 0.18, y, 0.45], 3.25, -20.0, 118.0)
                    elif task == "dm-humanoid-run":
                        y = float(position["torso"][0, 1])
                        camera.set_view([x + 0.48, y, 0.85], 3.65, -9.0, 102.0)
                    elif task == "dm-humanoid-walk":
                        y = float(position["torso"][0, 1])
                        camera.set_view([x + 0.25, y, 0.81], 3.1, -9.0, 105.0)
                    elif task == "dm-hopper-hop":
                        camera.set_view([x + 0.2, 0.0, 0.65], 2.7, -9.0, 92.0)
                    elif task == "dm-cheetah":
                        camera.set_view([x + 0.28, 0.0, 0.56], 2.65, -11.0, 92.0)
                    else:
                        camera.set_view([x + 0.45, 0.0, 0.88], 3.8, -9.0, 92.0)
                # Ground textures and lighting load asynchronously. Hold the reset pose
                # during warmup so recording starts at the first control step.
                if frame == 0:
                    for _ in range(64):
                        renderer.capture()
                recorder.render()
                state = env.step(actor.mean(state.obs.policy))
        finally:
            recorder.close()
    print(f"{task} iteration={iteration} seed={seed} frames={frames}")
    return train_seed, iteration, round(1 / dt), frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=[
            *TARGET_SPEED,
            *TOLERANCES,
            "dm-manipulator-bring-ball",
            "dm-finger-spin",
            "dm-finger-turn-easy",
            "dm-finger-turn-hard",
            "dm-humanoid-stand",
            "dm-humanoid-walk",
            "dm-quadruped-fetch",
            "dm-quadruped-escape",
            "dm-quadruped-run",
            "dm-quadruped-walk",
            "dm-humanoid-run",
            "dm-hopper-stand",
            "dm-hopper-hop",
            "dm-cheetah",
            "dm-reacher",
            "point_mass",
        ],
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--frames", type=int, help="Number of control steps to record (default: one episode)")
    args = parser.parse_args()
    record(args.task, args.checkpoint, args.output, args.seed, args.frames)
