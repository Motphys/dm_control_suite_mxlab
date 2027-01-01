# 发布训练曲线和策略回放

每项任务复验通过后，将最佳训练运行的完整曲线、选中检查点的评估结果和对应回放写入 `site/public/`，由 GitHub Actions 发布到[训练看板](https://motphys.github.io/dm_control_suite_mxlab/)。看板首页为任务总览（`#overview`），默认按最近发布排序。每个任务只展示当前的 50 Hz 训练结果。顶部显示全站达标数、最佳检查点用时中位数和训练总用时中位数。

右上角的 **EN / 中文** 按钮可切换语言。首次打开时中文浏览器显示中文，其他浏览器显示英文。手动切换后浏览器会记住选择。链接中的 `?lang=zh` 或 `?lang=en` 优先于本机偏好，例如 `?lang=en#dm-walker/rewards`。复制链接会带上当前语言。

总览支持按中文名、英文名或任务 ID 搜索、分类筛选、按用时排序以及列表和卡片视图切换。核心指标取各任务最佳检查点的首项评估结果。训练回报曲线按各自的数值范围绘制，蓝点标出最佳检查点。点击缩略图可直接回放，点击任务名称进入详情。

详情页的右侧目录可跳转到任务内各节，窄屏使用顶栏的目录按钮。“复制链接”包含当前任务和章节，例如 `#dm-walker/rewards`。看板每分钟检查数据变化，视频播放期间推迟更新。左侧达标数只统计已通过验收的任务。

## 目录与本地预览

以下命令均从仓库根目录执行。

- [public/](public/) 包含可直接托管的静态页面、结果清单和回放媒体。
- [scripts/](scripts/) 负责生成环境表、录制回放、汇总结果和构建站点。
- [Pages 工作流](../.github/workflows/pages.yml) 将构建产物 `site/_site/` 部署到 GitHub Pages。

策略视频（`.mp4`）和封面（`.jpg`）由 Git LFS 管理。安装 Git LFS 后，在仓库根目录拉取媒体，启动本机预览后打开 [localhost](http://127.0.0.1:8000/)。

```bash
git lfs install --local
git lfs pull
python -m http.server 8000 --bind 127.0.0.1 --directory site/public
```

## 维护中英文文案

两种语言共用 `results.json`、曲线和媒体。页面文案和结果说明以中文为源，在 [en.mjs](public/en.mjs) 中维护英文对应项。数值占位符 `{0}`、`{1}` 等按原文中的数字顺序编号，译文可调整顺序。任务 ID、注册名、实现函数和输入切片保持原样。

新增任务或修改文案后，运行 `node site/scripts/check_translations.mjs` 检查结果清单的翻译覆盖，再分别打开中英文版检查总览、图表和任务表格。

## 回放与封面

每个任务只保留当前回放和封面，文件名与任务 ID 一致。例如，行走任务使用 [dm-walker.mp4](public/media/videos/dm-walker.mp4) 和 [dm-walker.jpg](public/media/posters/dm-walker.jpg)。

- 视频存放在 `site/public/media/videos/<任务 ID>.mp4`。
- 封面存放在 `site/public/media/posters/<任务 ID>.jpg`。
- `results.json` 中的 `run_id`、`iteration` 和 `play_seed` 分别记录训练运行、检查点轮次和回放种子。重新录制时，发布脚本更新 `media_version`，浏览器据此刷新缓存。

## 发布到 GitHub Pages

首次启用时，先将仓库推送到 `Motphys/dm_control_suite_mxlab` 的 `main` 分支。公开仓库前检查全部待提交文件和历史记录。公开后，仓库中的源文件、实验记录和媒体均可下载，Pages 的发布范围只决定网站上能访问的文件。

1. 在[仓库 Pages 设置](https://github.com/Motphys/dm_control_suite_mxlab/settings/pages)的 **Build and deployment → Source** 选择 **GitHub Actions**。
2. 打开 [Dashboard Pages](https://github.com/Motphys/dm_control_suite_mxlab/actions/workflows/pages.yml)，选择 **Run workflow → main**，手动触发首次部署。页面地址以部署任务输出为准。
3. 在[总览](https://motphys.github.io/dm_control_suite_mxlab/)核对任务数，打开[行走奖励表](https://motphys.github.io/dm_control_suite_mxlab/#dm-walker/rewards)并刷新，检查曲线、视频播放与拖动。

后续将 `site/public/results.json`、对应的 MP4 和 JPG 一起提交。变更 `site/public/`、`site/scripts/` 或工作流时，PR 仅检查和构建。合入 `main` 后，若已启用 Pages，工作流会自动部署。启用前的推送只做检查和构建。

CI 检出仓库时下载 LFS 实体文件，检查媒体未被指针文件替代后，将实际视频和封面打包进 Pages 静态站点。CI 使用 Node 检查 JavaScript 语法和结果清单的英文翻译，再由 [build_pages.py](scripts/build_pages.py) 使用 Python 标准库将页面资源、结果清单和当前引用的媒体复制到独立的 `site/_site/` 目录。缺少回放、封面或训练回报曲线时，构建失败并保留已上线版本。CI 无需训练环境、GPU 或模型权重。请勿提交原始日志、权重、凭据及本机路径。

## 选择训练运行

1. 先根据任务验收协议确定哪些配置通过了复验。相同验收条件下优先选择独立任务指标好的运行，质量相当时优先选达到目标更快的运行。在本地保留各次运行的计时和评估记录。
2. 从同一个运行目录读取 TensorBoard 标量、APPO 检查点和任务配置。训练曲线默认按实际用时绘制，可切换到更新轮次。保留每次运行的完整曲线，不拼接不同种子的峰值。回报是带探索的近期回合均值，速度和高度是训练步统计，达标占比来自各检查点的确定性评估。
3. 对照视频检查是否存在奖励漏洞，单个视频不代表评估总体。例如，检查 Runner 达到目标速度时能否保持直立。

## 记录训练硬件与实际用时

在仓库根目录用计时脚本启动每次训练。该脚本透传 Hydra 参数给 `mxlab train`，自动将 `timing.json` 写入本次运行目录，打印路径和总耗时。每次只启动一个同名任务。以下示例使用 Runner 的复验预算。

```bash
source .venv/bin/activate
python scripts/train_timed.py dm-runner seed=7
python scripts/train_timed.py dm-runner seed=19
```

计时脚本在训练结束后将 CPU 型号和 APPO 实际选用的 GPU 型号写入 `timing.json` 的 `hardware` 字段。发布时只提取 `cpu` 和 `gpu`，不读取发布机器的硬件。总览显示各任务共用的型号，型号不同时显示“因任务而异”。任务详情显示所选训练运行的型号，缺失时显示“未记录”。

训练总耗时从启动 `mxlab` 子进程到它退出，包含启动、编译、训练、保存和退出清理。训练回报等曲线取 TensorBoard 标量写入时间减去启动时间，独立评估曲线的横坐标取对应的检查点落盘时刻。离线评估和录视频的时间不算入训练。请保留原始计时文件，不能用平均吞吐反推各轮用时。

## 环境设计表

发布时，`site/scripts/publish.py` 从当前任务配置生成环境表。训练、评估和录制应使用同一版本的环境代码。页面按指标、观测、奖励、动作、终止、事件连续展示。各表前三列依次是中文名称、Term 名称和实现函数或配置类。接入新项时在 `site/public/app.js` 按所属 Manager 补齐中文名称，观测和奖励优先使用配置中的分项名称。环境记录包含以下三部分。

- `observations` 按实际拼接顺序逐行记录观测名、Manager 项名、维度和物理含义。页面按维度累加生成批量策略输入的切片，左闭右开。发布前用仿真读数逐项核对。
- `reward` 记录 Manager 奖励项名、分项列表与每步总公式。分项各占一行，写出名称、权重或乘数、未加权公式及含义。区分组合公式里的分项和真正注册的 Manager 项。不要把独立验收指标列入奖励。
- `environment` 从 Manager 配置中枚举实际注册项，每个 term 一行。记录管理器、名称、实现函数或配置类、参数和行为。观测名称带组名。区分 `terminated` 和 `truncated`，标记事件触发模式和指标归约。步态或速度课程写在所属奖励项下，仿真时钟单独保存在 `simulation`。

时间、课程与步态参数来自 Manager 配置。观测布局、动作顺序、奖励公式与终止语义在 `site/scripts/environment.py` 维护，改动相应任务时同步核对。每条训练结果只展示一份环境配置。发布前核对运行记录与当前配置。重构后若只有实现函数名变化，静态核对输入绑定、计算公式、事件时序和归约方式，确认等价后直接更新对应的实现名。发布其他任务时不改写这条记录。不同控制频率的独立实验各自使用对应的配置。

发布脚本核对两次训练的任务配置与预算。如果旧运行目录包含 `environment.json`，还会核对该记录与当前环境表是否一致。新运行只保存计时数据，发布前需确认训练时的环境定义与当前代码一致。新任务接入时一并提供环境表，将独立验收条件放在评估区。表格只包含可公开的参数和说明，不写入本地路径。

## 验收与录制

按[训练与评估步骤](../docs/training.md#复现步骤)生成两次训练的评估记录。将 `RUN` 设为要录制的运行目录，`REPEAT` 设为另一训练种子的运行目录。验收和发布共用 [evaluation 中的规则](../src/dmcontrol_mxlab/evaluation/acceptance.py)。复核组只用于确认连续达标，选模只用主评估组。

在仓库根目录激活环境，准备 FFmpeg 和可用的 MotrixSim 渲染设备。只加载可信的本地权重。下面以 Runner 为例，取第 6 秒的画面作为封面。

```bash
source .venv/bin/activate
python -m dmcontrol_mxlab.evaluation --verify "$RUN" "$REPEAT" &&
  OMP_NUM_THREADS=2 TORCH_COMPILE_DISABLE=1 python site/scripts/publish.py "$RUN" \
    --repeat "$REPEAT/eval.jsonl" --play-seed 7 --poster-time 6
```

省略 `--repeat` 时只生成“验证中”的预览。不同训练运行之间按通过状态和最佳占比拒绝较差的替换。同一运行更换独立初态复评时按实更新，即使分数降低。发布脚本在视频和封面都生成成功后覆盖同名文件，再更新 `site/public/results.json`。

任务回放与交互查看使用同一份 `ControlSuiteSceneCfg`。修改公共天空盒或光照时，检查水平视角下的天空颜色和俯拍时的地面、阴影与目标对比度。预热时保持初态不动，确认第一帧已有完整模型和纹理。按已发布的检查点、回放种子和控制频率重录受影响的任务，同步替换封面。

视频在 `mode="play"` 下重新仿真，使用 APPO 策略均值，每个控制步录一帧。评估和录制从环境配置读取最大步数，帧率按控制周期计算。发布前检查本次运行的环境表与录制环境是否一致。为跟踪高速移动的躯干，离线录制工具通过 MotrixLab 0.6.0 渲染器的内部相机更新视点。升级框架后应重新检查相机和画面。

## 更新 Reacher 和 Point Mass

两项任务使用同一个评估入口和发布流程。录制时将 `--poster-time` 设为 `0.16`。

训练曲线中的命中或成功占比和平均距离来自带探索的回合统计，独立达标曲线只用各检查点的确定性动作。两项任务均俯拍。Point Mass 根据每次重置的起点和目标重新取景，回合内保持相机固定。Reacher 的蓝色圆点为目标，视频覆盖一个回合。Point Mass 的蓝色质点需要停留在红色目标中心附近，成功后自动重置。视频覆盖多个回合，评估只统计每个初态的首回合。按成功率选择，平分时优先选平均完成时间较短的策略。

## 更新 LQR 2-1 和 6-2

使用上面的双组初态评估流程，指定 `TASK=dm-lqr-2-1` 或 `TASK=dm-lqr-6-2`，回放种子 7，封面取 0.02 秒。检查最后 1 秒的连续稳定与提前终止，选择稳定成功率最高、平均稳定用时最短的检查点。训练曲线记录每回合的平均位置和速度范数。金色线指示原点，蓝色质块有电机驱动。

## 更新 Cheetah

使用同一双组初态评估流程，指定 `TASK=dm-cheetah`，回放种子 7，封面取 5.5 秒。起跑 2 秒后才计入独立评估。训练曲线中的速度和高度包括起跑阶段。回放使用跟踪视角，检查前后腿落地、腾空和躯干方向。

## 更新 Hopper 站立

使用同一双组初态评估流程，指定 `TASK=dm-hopper-stand`，回放种子 7，封面取 5.5 秒。训练每回合 5 秒。验收使用完整 20 秒和相对脚部高度，持续站稳还要求足部接触、躯干直立、水平速率低。固定相机检查起身和漂移。

## 接入其他任务

任务目录已包含全部 21 项。新任务先实现自身评估和场景取景，再更新发布脚本。保留 `catalog` 和其他任务的记录，只按任务 ID 替换对应条目。每条结果在 `fields` 指定评估字段、中文名称和单位，百分比使用 0 到 1 的数值。用 `selection`、`definition` 和 `note` 说明选模、验收和回放条件。曲线按轮次升序排列，至少提供 `return`。对于其他物理量，按任务增加曲线名称和单位，不套用行走阈值。

## 更新 Hopper 前跳

使用 `TASK=dm-hopper-hop` 和 20 秒跟随视角，回放种子 7。评估同时检查各窗口的前进速度、姿态和确实腾空后再次落地的次数。按窗口内平均前进速度至少 0.6 m/s 验收。首回合结束后不累计后续轨迹。只在两组初态和两个训练种子均连续确认后发布。

## 更新 Finger 旋转

使用 `TASK=dm-finger-spin` 和固定正面相机。按目标方向记录转子有向角速度，回放起始种子 7，播放 10 秒。选择检查点时比较持续转动的达标窗口占比，另列方向正确和瞬时转速达标的时间占比。

## 更新 Finger 定向旋转

选择 `TASK=dm-finger-turn-easy` 或 `TASK=dm-finger-turn-hard`，分别使用对应任务的完整配置、检查点和评估。青色标记显示转子指定端，红色显示目标。验收按环境中的 XZ 平面距离计算，同时核对连续命中 1 秒的初态比例。只在实际评估半径与任务目标一致时发布。

## 更新 Manipulator 搬球

使用 `TASK=dm-manipulator-bring-ball`，训练回合为 4 秒，评估和回放为 10 秒。送达要求球心靠近目标、手部接触球，并且球心同时高出支撑面。两侧斜坡也属于支撑面。按稳定送达率选优。首次连续送达 0.5 秒后，从下一步到回合结束都要保持送达，至少再保持 0.5 秒。用这个时段内根、肩、肘、腕四关节的实际角速度计算均方根，超过 0.5 rad/s 的初态不计为稳定送达。发布前检查初态、抓取、运输和最终保持，避免把顶在墙上或抛过目标的轨迹计为送达。

## 更新 Humanoid 站立

使用 `TASK=dm-humanoid-stand`。训练回合 2.5 秒，评估和回放 25 秒。固定镜头检查双脚有没有滑动或翻转，并对照头部高度、躯干倾角和质心水平速率。回放期间若发生重置，应检查同一条轨迹的提前结束指标。姿态扭曲或靠关节限位维持平衡时，先核对关节读数再决定是否发布。

## 更新 Humanoid 行走

使用 `TASK=dm-humanoid-walk`，训练 4 秒，验收和回放 25 秒。使用跟随躯干的侧视镜头，检查落脚、左右脚交替前进、两臂摆动和躯干是否大幅扭转。脚底的两个碰撞体分别检查地面接触，行动窗口和滑动指标按首回合记录。相机也会跟随侧移，横向漂移应查看 `drift_m_s`，不能仅凭视频判断。

## 更新 Humanoid 奔跑

使用 `TASK=dm-humanoid-run`。训练回合 8 秒，保留完整 25 秒的回放。速度和步态同时达标的窗口比例为主指标。检查侧视镜头中的双脚腾空和交替落地，另查支撑脚水平速率。腾空达标窗口只统计完整窗口中双脚同时离地至少 40 ms 再落地至少三次的窗口，占比分母为全部窗口。

## Quadruped Walk

使用 `TASK=dm-quadruped-walk`，保留 20 秒完整回放。检查四只脚均抬起落下，且没有持续侧移。常规评估固定初始朝向。另测初始偏航时，使用 `--comparison` 补充同一组初态下零修正与当前最佳策略的实测结果。

可单独复现行走和奔跑的偏航对照。以下命令在仓库根目录执行，先设置对应的 `TASK` 和 `CHECKPOINT`。保留 20 秒评估时长，启用训练时的朝向扰动。补充试验不参与选优。

```bash
python -m dmcontrol_mxlab.evaluation --task "$TASK" --training-heading --zero
python -m dmcontrol_mxlab.evaluation --task "$TASK" --training-heading "$CHECKPOINT"
```

## Quadruped Run

使用 `TASK=dm-quadruped-run`，完整回放 20 秒。按每个窗口的速度、侧移、姿态、四足迈步、腾空和滑动评分。检查前 2 秒的起跑姿态，确认高速奔跑中四足持续抬落，按与行走相同的方法补充偏航对照。

## Quadruped Escape

使用 `TASK=dm-quadruped-escape`。躯干到达 30 m 逃离半径或翻倒时自动开始下一回合，仅首回合参与评分。高度场向终点外延伸，整个地面共用 `motphys-ground` 材质。越过山脊后逐渐转动镜头、增大俯角并拉远，确保下坡直至重置前地形持续可见。检查前脚越过 30 m 时仍有支撑，画面无露底或共面闪烁。

## Quadruped Fetch

使用 `TASK=dm-quadruped-fetch`，在同一视野中展示机器人、蓝球和红色目标。回放 20 秒，送达后自动重置。主指标另查首回合的实际接触。用 `python -m dmcontrol_mxlab.evaluation --task dm-quadruped-fetch --zero` 测不加策略修正时的参考控制表现，发布时通过 `--comparison` 注明送达率与耗时对照。
