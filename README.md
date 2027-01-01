# DM Control for MotrixLab

**English** · [简体中文](README.zh-CN.md)

Train a biped to walk, a hopper to jump, or a robotic arm to move a ball. Explore **21 tasks from the DeepMind Control Suite**, each with a training configuration, learning curves, and a policy replay.

https://github.com/user-attachments/assets/51b4cb29-7a38-4127-a032-900e6c4fa700

## Contents

- **[Training dashboard](https://motphys.github.io/dm_control_suite_mxlab/?lang=en)**
- [Watch the 44-second demo](https://github.com/Motphys/dm_control_suite_mxlab/issues/1)
- [Training results](#training-results)
  - [Full results (中文)](docs/training.md#最终结果)
- [Quick start](#quick-start)
- [Task gallery](#task-gallery)
- [Customize tasks and reproduce results](#customize-tasks-and-reproduce-results)
- [Related projects](#related-projects)
- [License and credits](#license-and-credits)

## Training results

**All 21 tasks passed validation.** We trained each task from scratch with two different random seeds. The dashboard features one full run per task. Median wall-clock time across those runs was **2 min 56 s**, including compilation and checkpoint saves.

| Task | Metric | Validation result | Full training time |
| --- | --- | ---: | ---: |
| Biped Walk | Walking segments with alternating steps, clean footfalls, and limited slip | 99.02% | 2 min 59 s |
| Quadruped Fetch | Trials with the ball in the target zone for at least 0.2 s | 100% | 2 min 56 s |
| Bring Ball | Trials where the arm delivered the ball and held steady | 95.31% | 8 min 30 s |

We selected each checkpoint on one set of initial states and validated it on 128 others. The dashboard pairs policy replays with learning curves plotted against elapsed time. It also lists each observation, action, reward, and termination condition.

## Quick start

Install the dependencies with uv and train a walking policy.

```bash
git clone https://github.com/Motphys/dm_control_suite_mxlab.git
cd dm_control_suite_mxlab
uv sync --locked
source .venv/bin/activate
mxlab train task=dm-walker/motrix.appo
```

Training saves results in `runs/dm-walker/`. Once a checkpoint is available, replay the policy.

```bash
mxlab play env=dm-walker
```

Run `mxlab view env=dm-walker` to inspect the scene or `tensorboard --logdir runs/dm-walker` to monitor training.

## Task gallery

Select a poster to explore the replay, learning curves, and environment design. To try another task, replace `dm-walker` in the commands above with the environment ID below its poster.

<table>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-stander"><img src="site/public/media/posters/dm-stander.jpg" alt="Biped Stand" width="260"><br><strong>Biped Stand</strong></a><br>
      <code>dm-stander</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-walker"><img src="site/public/media/posters/dm-walker.jpg" alt="Biped Walk" width="260"><br><strong>Biped Walk</strong></a><br>
      <code>dm-walker</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-runner"><img src="site/public/media/posters/dm-runner.jpg" alt="Biped Run" width="260"><br><strong>Biped Run</strong></a><br>
      <code>dm-runner</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-humanoid-stand"><img src="site/public/media/posters/dm-humanoid-stand.jpg" alt="Humanoid Stand" width="260"><br><strong>Humanoid Stand</strong></a><br>
      <code>dm-humanoid-stand</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-humanoid-walk"><img src="site/public/media/posters/dm-humanoid-walk.jpg" alt="Humanoid Walk" width="260"><br><strong>Humanoid Walk</strong></a><br>
      <code>dm-humanoid-walk</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-humanoid-run"><img src="site/public/media/posters/dm-humanoid-run.jpg" alt="Humanoid Run" width="260"><br><strong>Humanoid Run</strong></a><br>
      <code>dm-humanoid-run</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-hopper-stand"><img src="site/public/media/posters/dm-hopper-stand.jpg" alt="Hopper Stand" width="260"><br><strong>Hopper Stand</strong></a><br>
      <code>dm-hopper-stand</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-hopper-hop"><img src="site/public/media/posters/dm-hopper-hop.jpg" alt="Hopper Hop" width="260"><br><strong>Hopper Hop</strong></a><br>
      <code>dm-hopper-hop</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-cheetah"><img src="site/public/media/posters/dm-cheetah.jpg" alt="Cheetah Run" width="260"><br><strong>Cheetah Run</strong></a><br>
      <code>dm-cheetah</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-quadruped-walk"><img src="site/public/media/posters/dm-quadruped-walk.jpg" alt="Quadruped Walk" width="260"><br><strong>Quadruped Walk</strong></a><br>
      <code>dm-quadruped-walk</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-quadruped-run"><img src="site/public/media/posters/dm-quadruped-run.jpg" alt="Quadruped Run" width="260"><br><strong>Quadruped Run</strong></a><br>
      <code>dm-quadruped-run</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-quadruped-escape"><img src="site/public/media/posters/dm-quadruped-escape.jpg" alt="Quadruped Escape" width="260"><br><strong>Quadruped Escape</strong></a><br>
      <code>dm-quadruped-escape</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-quadruped-fetch"><img src="site/public/media/posters/dm-quadruped-fetch.jpg" alt="Quadruped Fetch" width="260"><br><strong>Quadruped Fetch</strong></a><br>
      <code>dm-quadruped-fetch</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-manipulator-bring-ball"><img src="site/public/media/posters/dm-manipulator-bring-ball.jpg" alt="Bring Ball" width="260"><br><strong>Bring Ball</strong></a><br>
      <code>dm-manipulator-bring-ball</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-reacher"><img src="site/public/media/posters/dm-reacher.jpg" alt="Reacher" width="260"><br><strong>Reacher</strong></a><br>
      <code>dm-reacher</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-finger-spin"><img src="site/public/media/posters/dm-finger-spin.jpg" alt="Finger Spin" width="260"><br><strong>Finger Spin</strong></a><br>
      <code>dm-finger-spin</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-finger-turn-easy"><img src="site/public/media/posters/dm-finger-turn-easy.jpg" alt="Finger Turn Easy" width="260"><br><strong>Finger Turn Easy</strong></a><br>
      <code>dm-finger-turn-easy</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-finger-turn-hard"><img src="site/public/media/posters/dm-finger-turn-hard.jpg" alt="Finger Turn Hard" width="260"><br><strong>Finger Turn Hard</strong></a><br>
      <code>dm-finger-turn-hard</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#point_mass"><img src="site/public/media/posters/point_mass.jpg" alt="Point Mass" width="260"><br><strong>Point Mass</strong></a><br>
      <code>point_mass</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-lqr-2-1"><img src="site/public/media/posters/dm-lqr-2-1.jpg" alt="LQR 2×1" width="260"><br><strong>LQR 2×1</strong></a><br>
      <code>dm-lqr-2-1</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=en#dm-lqr-6-2"><img src="site/public/media/posters/dm-lqr-6-2.jpg" alt="LQR 6×2" width="260"><br><strong>LQR 6×2</strong></a><br>
      <code>dm-lqr-6-2</code>
    </td>
  </tr>
</table>

All policies run at 50 Hz. Each control step spans two 10 ms physics steps.

## Customize tasks and reproduce results

- **Environment design** · The [Walker configuration](src/dmcontrol_mxlab/tasks/walker/cfg.py) shows how to combine observations, actions, rewards, and termination conditions. Find models and task logic in [tasks](src/dmcontrol_mxlab/tasks/) and shared functions in [common/mdp](src/dmcontrol_mxlab/common/mdp/).
- **Training configuration** · Each [task configuration](configs/task/) builds on the [APPO defaults](configs/dmcontrol/appo.yaml) and sets its own training budget and hyperparameters.
- **Policy evaluation** · Follow the [reproduction guide (中文)](docs/training.md#复现步骤) to time training, evaluate checkpoints, and validate results. Each task has [acceptance criteria](src/dmcontrol_mxlab/evaluation/acceptance.py) independent of its training reward.
- **Training dashboard** · The [dashboard guide (中文)](site/README.md) covers local previews, recording replays, and publishing updated curves.

## Related projects

- **[MotrixLab](https://github.com/Motphys/MotrixLab)** is a reinforcement learning framework for robotics. We use its Manager API to define observations, actions, and rewards, and its built-in APPO algorithm to train policies.
- **[MotrixSim](https://github.com/Motphys/motrixsim)** is a physics engine for large-scale parallel simulation. It models joint motion and contact, from a foot landing on the ground to a gripper closing around a ball.

## License and credits

This project is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for code, model, and asset credits.
