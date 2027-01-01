# DM Control for MotrixLab

[English](README.md) · **简体中文**

**21 个 DeepMind Control Suite 任务**，从双足行走、单腿跳跃到机械臂搬球和四足脱困。每个任务都提供训练配置、学习曲线和策略回放。

https://github.com/user-attachments/assets/38176ce9-cb03-479c-8e5f-93bd9155f242

## 目录

- **[中英文训练看板](https://motphys.github.io/dm_control_suite_mxlab/?lang=zh)**
- [观看 44 秒演示](https://github.com/Motphys/dm_control_suite_mxlab/issues/1)
- [训练效果](#训练效果)
  - [查看全部实测结果](docs/training.md#最终结果)
- [快速开始](#快速开始)
- [任务列表](#任务列表)
- [修改任务与复现实验](#修改任务与复现实验)
- [相关项目](#相关项目)
- [许可与致谢](#许可与致谢)

## 训练效果

**21 个任务全部通过复验。** 每个任务用两个随机种子分别从头训练。看板收录的 21 次完整训练用时中位数为 **2 分 56 秒**，包含编译和保存检查点的时间。

| 任务 | 评估指标 | 复核结果 | 完整训练用时 |
| --- | --- | ---: | ---: |
| 二维行走 | 交替迈步、落脚和脚底滑动均达标的片段占比 | 99.02% | 2 分 59 秒 |
| 四足取物 | 将球送入目标区并保持 0.2 秒的成功率 | 100% | 2 分 56 秒 |
| 机械臂搬球 | 将球送到目标位置并保持手臂稳定的成功率 | 95.31% | 8 分 30 秒 |

每个任务先通过主评估选出最佳检查点，再用另一组 128 个初始状态复核。看板将策略回放和按实际用时绘制的训练曲线放在一起，并逐项列出观测、动作、奖励和终止条件。

## 快速开始

以二维行走为例，使用 uv 安装依赖并启动训练。

```bash
git clone https://github.com/Motphys/dm_control_suite_mxlab.git
cd dm_control_suite_mxlab
uv sync --locked
source .venv/bin/activate
mxlab train task=dm-walker/motrix.appo
```

训练结果保存在 `runs/dm-walker/`。生成检查点后，运行以下命令回放策略。

```bash
mxlab play env=dm-walker
```

用 `mxlab view env=dm-walker` 查看仿真场景，或用 `tensorboard --logdir runs/dm-walker` 跟踪训练进度。

## 任务列表

点击封面查看策略回放、训练曲线和环境设计。切换任务时，将 `dm-walker` 替换为图下的环境名。

<table>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-stander"><img src="site/public/media/posters/dm-stander.jpg" alt="二维站立" width="260"><br><strong>二维站立</strong></a><br>
      <code>dm-stander</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-walker"><img src="site/public/media/posters/dm-walker.jpg" alt="二维行走" width="260"><br><strong>二维行走</strong></a><br>
      <code>dm-walker</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-runner"><img src="site/public/media/posters/dm-runner.jpg" alt="二维奔跑" width="260"><br><strong>二维奔跑</strong></a><br>
      <code>dm-runner</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-humanoid-stand"><img src="site/public/media/posters/dm-humanoid-stand.jpg" alt="人形站立" width="260"><br><strong>人形站立</strong></a><br>
      <code>dm-humanoid-stand</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-humanoid-walk"><img src="site/public/media/posters/dm-humanoid-walk.jpg" alt="人形行走" width="260"><br><strong>人形行走</strong></a><br>
      <code>dm-humanoid-walk</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-humanoid-run"><img src="site/public/media/posters/dm-humanoid-run.jpg" alt="人形奔跑" width="260"><br><strong>人形奔跑</strong></a><br>
      <code>dm-humanoid-run</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-hopper-stand"><img src="site/public/media/posters/dm-hopper-stand.jpg" alt="单腿站立" width="260"><br><strong>单腿站立</strong></a><br>
      <code>dm-hopper-stand</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-hopper-hop"><img src="site/public/media/posters/dm-hopper-hop.jpg" alt="单腿跳跃" width="260"><br><strong>单腿跳跃</strong></a><br>
      <code>dm-hopper-hop</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-cheetah"><img src="site/public/media/posters/dm-cheetah.jpg" alt="猎豹奔跑" width="260"><br><strong>猎豹奔跑</strong></a><br>
      <code>dm-cheetah</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-quadruped-walk"><img src="site/public/media/posters/dm-quadruped-walk.jpg" alt="四足行走" width="260"><br><strong>四足行走</strong></a><br>
      <code>dm-quadruped-walk</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-quadruped-run"><img src="site/public/media/posters/dm-quadruped-run.jpg" alt="四足奔跑" width="260"><br><strong>四足奔跑</strong></a><br>
      <code>dm-quadruped-run</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-quadruped-escape"><img src="site/public/media/posters/dm-quadruped-escape.jpg" alt="四足脱困" width="260"><br><strong>四足脱困</strong></a><br>
      <code>dm-quadruped-escape</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-quadruped-fetch"><img src="site/public/media/posters/dm-quadruped-fetch.jpg" alt="四足取物" width="260"><br><strong>四足取物</strong></a><br>
      <code>dm-quadruped-fetch</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-manipulator-bring-ball"><img src="site/public/media/posters/dm-manipulator-bring-ball.jpg" alt="机械臂搬球" width="260"><br><strong>机械臂搬球</strong></a><br>
      <code>dm-manipulator-bring-ball</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-reacher"><img src="site/public/media/posters/dm-reacher.jpg" alt="机械臂触达" width="260"><br><strong>机械臂触达</strong></a><br>
      <code>dm-reacher</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-finger-spin"><img src="site/public/media/posters/dm-finger-spin.jpg" alt="手指旋转" width="260"><br><strong>手指旋转</strong></a><br>
      <code>dm-finger-spin</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-finger-turn-easy"><img src="site/public/media/posters/dm-finger-turn-easy.jpg" alt="手指转向·简单" width="260"><br><strong>手指转向·简单</strong></a><br>
      <code>dm-finger-turn-easy</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-finger-turn-hard"><img src="site/public/media/posters/dm-finger-turn-hard.jpg" alt="手指转向·困难" width="260"><br><strong>手指转向·困难</strong></a><br>
      <code>dm-finger-turn-hard</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#point_mass"><img src="site/public/media/posters/point_mass.jpg" alt="质点导航" width="260"><br><strong>质点导航</strong></a><br>
      <code>point_mass</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-lqr-2-1"><img src="site/public/media/posters/dm-lqr-2-1.jpg" alt="线性调节·2×1" width="260"><br><strong>线性调节·2×1</strong></a><br>
      <code>dm-lqr-2-1</code>
    </td>
    <td align="center" width="33%">
      <a href="https://motphys.github.io/dm_control_suite_mxlab/?lang=zh#dm-lqr-6-2"><img src="site/public/media/posters/dm-lqr-6-2.jpg" alt="线性调节·6×2" width="260"><br><strong>线性调节·6×2</strong></a><br>
      <code>dm-lqr-6-2</code>
    </td>
  </tr>
</table>

所有任务的控制频率为 50 Hz，每个控制步包含两个 10 ms 的物理步。

## 修改任务与复现实验

- **环境设计** · 从 [Walker 配置](src/dmcontrol_mxlab/tasks/walker/cfg.py) 查看如何组合观测、动作、奖励和终止条件。[任务目录](src/dmcontrol_mxlab/tasks/) 包含各任务的模型和实现，跨任务复用的函数放在 [common/mdp](src/dmcontrol_mxlab/common/mdp/)。
- **训练配置** · 各任务继承[公共 APPO 配置](configs/dmcontrol/appo.yaml)，在[各自的配置文件](configs/task/)中调整训练预算和超参数。
- **策略评估** · 按[复现步骤](docs/training.md#复现步骤)记录训练用时、评估检查点并复核结果。各任务的[验收规则](src/dmcontrol_mxlab/evaluation/acceptance.py)独立于训练回报。
- **训练看板** · [本地预览与发布指南](site/README.md)介绍如何查看看板、录制回放和更新训练曲线。

## 相关项目

- **[MotrixLab](https://github.com/Motphys/MotrixLab)** 是机器人强化学习框架。本项目用它的 Manager API 定义观测、动作和奖励，用内置的 APPO 训练策略。
- **[MotrixSim](https://github.com/Motphys/motrixsim)** 是支持大规模并行仿真的物理引擎。它模拟关节运动，以及脚掌着地、机械臂抓球等接触过程。

## 许可与致谢

本项目采用 [Apache 2.0 许可](LICENSE)。代码、模型和资源来源见 [NOTICE](NOTICE)。
