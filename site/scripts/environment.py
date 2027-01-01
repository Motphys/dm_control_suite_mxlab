"""Public descriptions of the training environments shown on the results page."""


def environment_design(task: str) -> dict:
    from motrix_env_core import registry

    cfg = registry.make_env_config(task)
    if task in {"dm-quadruped-walk", "dm-quadruped-run", "dm-quadruped-escape", "dm-quadruped-fetch"}:
        return quad_design(cfg)
    if task in {"dm-humanoid-stand", "dm-humanoid-walk", "dm-humanoid-run"}:
        return humanoid_design(cfg)
    if task == "dm-manipulator-bring-ball":
        return ball_design(cfg)
    if task.startswith("dm-finger-"):
        return finger_design(cfg)
    if task in {"dm-hopper-stand", "dm-hopper-hop"}:
        return hopper_design(cfg)
    if task == "dm-cheetah":
        return cheetah_design(cfg)
    if task == "dm-lqr-6-2":
        return lqr_design(cfg, 6, "q4、q5")
    if task == "dm-lqr-2-1":
        return lqr_design(cfg, 2, "q1")
    if task == "point_mass":
        return point_design(cfg)
    if task == "dm-reacher":
        return reacher_design(cfg)
    walking = task == "dm-walker"
    standing = task == "dm-stander"
    reward_name = {"dm-walker": "forward", "dm-runner": "running", "dm-stander": "standing"}[task]
    reward = cfg.rewards[reward_name]
    params = reward.params
    first, second = ("右腿", "左腿") if standing else ("本步落地腿", "下步落地腿")
    first_leg, second_leg = ("右腿", "左腿") if standing else ("本步计划落地腿", "下步计划落地腿")
    # Group the raw policy vector in its actual concatenation order.
    observations = [
        ["躯干朝向", "torso_pitch", 2, "躯干俯仰角的正弦、余弦。"],
        [f"{first}朝向", "leg_pitch", 6, f"{first_leg}的大腿、小腿、脚掌的世界俯仰角，每个刚体依次取正弦、余弦。"],
        [f"{second}朝向", "leg_pitch", 6, f"{second_leg}的大腿、小腿、脚掌的世界俯仰角，每个刚体依次取正弦、余弦。"],
        ["躯干高度", "torso_height", 1, "躯干在世界坐标系中的高度，单位为 m。"],
        ["根部速度", "root_velocity", 3, "依次为竖直速度、水平速度（m/s）和俯仰角速度（rad/s）。"],
        [f"{first}关节速度", "joint_velocity", 3, f"{first_leg}的髋、膝、踝的关节角速度（rad/s）。"],
        [f"{second}关节速度", "joint_velocity", 3, f"{second_leg}的髋、膝、踝的关节角速度（rad/s）。"],
    ]
    components = [
        ["高度", "乘数", f"clip(h / {params['height']:g}, 0, 1)²", f"躯干高度 h 达到 {params['height']:g} m 时取 1。"],
        ["直立度", "乘数", "(1 + cos θ) / 2", "θ 为躯干俯仰角。直立时取 1，水平时取 0.5。"],
    ]
    if not standing:
        goal = cfg.metrics["at_goal"].params
        speed = params["speed"]
        half_cycle_seconds = cfg.actions["motors"].half_cycle * cfg.ctrl_dt
        observations.append(
            [
                "步态相位",
                "phase",
                2,
                f"半周期相位角的正弦、余弦。相位角从 0 递增至 π，每 {half_cycle_seconds:g} s 交换腿序并从 0 重新开始。",
            ]
        )
    if standing:
        total = "高度 × 直立度"
        schedule = ""
    elif walking:
        track = cfg.rewards["foot_tracking"].params
        target = cfg.rewards["pace"].params["target_speed"]
        weights = {name: f"{term.weight * cfg.ctrl_dt:.2f}" for name, term in cfg.rewards.items()}
        components.extend(
            [
                ["站姿", weights["standing"], "1", "静止时仍能通过起身和站直得分。"],
                ["前进", weights["forward"], f"clip(v / {speed:g}, 0, 1)", f"前进速度 v 达到 {speed:g} m/s 时取 1。"],
                [
                    "配速",
                    weights["pace"],
                    f"exp(−2(v − {target:g})²)",
                    f"速度越接近 {target:g} m/s，得分越高。",
                ],
                [
                    "足部跟踪",
                    weights["foot_tracking"],
                    "双脚平均 exp(−12Δx² − 65Δz² − 7qᵧ²)",
                    "Δx、Δz 为脚掌相对躯干的水平位置误差和离地高度误差（m）。qᵧ 是脚掌姿态四元数的 Y 分量，脚掌水平时为 0。",
                ],
            ]
        )
        total = f"高度 × 直立度 × ({weights['standing']} + {weights['forward']} × 前进 + {weights['pace']} × 配速 + {weights['foot_tracking']} × 足部跟踪)"
        schedule = (
            f"步态周期 {track['cycle']:g} s，左右脚相差半个周期。支撑期占 {track['stance']:.0%}，"
            f"参考抬脚高度 {track['clearance'] * 100:g} cm。"
        )
    else:
        weight = cfg.rewards["standing"].weight * cfg.ctrl_dt
        running = reward.weight * cfg.ctrl_dt
        components.extend(
            [
                ["站姿", f"{weight:.2f}", "1", "静止时仍能通过起身和站直得分。"],
                ["前进", f"{running:.2f}", "clip(v / 目标速度, 0, 1)", "前进速度 v 达到当前课程目标时取 1。"],
            ]
        )
        total = f"高度 × 直立度 × ({weight:.2f} + {running:.2f} × 前进)"
        schedule = (
            f"训练前 {params['ramp_steps']:,} 个控制步将目标速度从 {params['initial_speed']:g} "
            f"线性提高到 {speed:g} m/s。评估和回放的奖励按 {speed:g} m/s 计算，验收速度下限仍为 {goal['speed']:g} m/s。"
        )
    order = "先右腿、后左腿" if standing else "先本步计划落地的腿、后另一条腿，初始右腿在前，每半周期交换顺序"
    pitch = "躯干俯仰角在 [−π, π] 均匀采样"
    if task == "dm-runner":
        fraction = cfg.events["pose"].params["negative_pitch_fraction"]
        pitch = (
            f"训练时以 {fraction:.0%} 的概率在 [−π, 0) 均匀采样俯仰角，其余在 [0, π] 均匀采样。"
            "评估和回放时在 [−π, π] 均匀采样"
        )
    descriptions = {
        "policy.torso_pitch": "2 维。躯干在世界坐标系中的俯仰角，以正弦和余弦表示。",
        "policy.leg_pitch": "12 维。两腿各三个刚体的俯仰角，以正弦和余弦表示，腿序与动作一致。",
        "policy.torso_height": "1 维。躯干在世界坐标系中的高度（m）。",
        "policy.root_velocity": "3 维。根部的竖直速度、水平速度和俯仰角速度。",
        "policy.joint_velocity": "6 维。双腿髋、膝、踝的角速度，腿序与动作一致。",
        "policy.phase": "2 维。用当前回合的控制步数计算步态相位的正弦和余弦。",
        "motors": f"6 维连续动作。{order}，每腿依次控制髋、膝、踝。控制范围 [−1, 1]，传动比为 100、50、20。",
        "forward": "站姿得分乘以前进速度达成比例，终止步为 0。",
        "pace": "站姿得分乘以配速得分，终止步为 0。",
        "foot_tracking": f"站姿得分乘以两脚的平均跟踪得分，终止步为 0。{schedule}",
        "standing": "高度与直立度的乘积，终止步为 0。",
        "running": f"站姿得分乘以前进速度达成比例，终止步为 0。{schedule}",
        "pose": (f"{cfg.events['pose'].mode} · 根部平移归零，{pitch}，双腿关节角在各自限位内均匀采样。"),
        "invalid": "广义位置或速度出现 NaN 时提前终止。跌倒后仍可尝试起身。",
        "time_out": f"经过 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s）后超时截断并自动重置。",
        "forward_speed": "躯干子树质心沿世界 X 轴的速度（m/s）。",
        "torso_height": "躯干在世界坐标系中的高度（m）。",
        "torso_upright": "躯干俯仰角的余弦。竖直向上为 1，水平为 0。",
    }
    if standing:
        play = cfg.for_play()
        descriptions["time_out"] = (
            f"训练 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s），"
            f"评估和回放 {play.max_episode_steps:,} 个控制步（{play.max_episode_seconds:g} s）后超时截断并自动重置。"
        )
    else:
        descriptions["at_goal"] = f"躯干高度 ≥ {goal['height']:g} m 且前进速度 ≥ {goal['speed']:g} m/s 的时间占比。"
    return _design(cfg, descriptions, observations, components, total)


def humanoid_design(cfg) -> dict:
    observations = [
        ["关节角度", "joint_position", 21, "腹部、右腿、左腿、右臂、左臂，按电机顺序，相对参考姿态的弧度值。"],
        ["关节角速度", "joint_velocity", 21, "按相同顺序排列，单位 rad/s。"],
        ["重力方向", "gravity", 3, "世界向下单位向量在躯干坐标系中的分量。"],
        ["躯干角速度", "angular_velocity", 3, "在躯干坐标系中的角速度（rad/s）。"],
        ["质心速度", "com_velocity", 3, "全身质心在世界坐标系中的速度（m/s）。"],
        ["头部高度", "height", 1, "头部中心的世界高度（m）。"],
    ]
    play = cfg.for_play()
    events = cfg.events
    stops = cfg.terminations
    servo = cfg.actions["motors"]
    if "travel" in cfg.rewards:
        observations.extend(
            [
                ["躯干朝向", "heading", 2, "躯干前向轴在世界 X、Y 轴上的分量。"],
                ["步态相位", "phase", 2, f"相位的正弦、余弦。完整周期 {servo.period * cfg.ctrl_dt:g} s。"],
                ["上一步动作", "previous_action", 21, "上一个控制步的原始策略输出，与电机顺序相同。"],
            ]
        )
    scale = f"{servo.scale:g} rad"
    if "travel" in cfg.rewards:
        scale += f"（手臂为 {servo.arm_scale:g} rad）"
    descriptions = {
        "motors": f"按腹部、右腿、左腿、右臂、左臂顺序输出 21 个目标。动作裁剪到 [−1, 1] 后乘 {scale}，限制到各关节范围。每控制步按 {servo.kp:g} × 角度误差 − {servo.kd:g} × 角速度计算电机输入，再裁剪到 [−1, 1]。",
        **{f"policy.{term}": f"{size} 维。{text}" for _, term, size, text in observations},
        "base": f"sim_reset · 躯干中心水平坐标归零，初始高度 {events['base'].params['height']:g} m。",
        "joints": f"sim_reset · 各角度在 ±{events['joints'].params['span']:g} rad 与各自关节限位的交集中均匀采样。",
        "velocity": f"sim_reset · 基座线速度、角速度与关节角速度在 ±{events['velocity'].params['span']:g} 内均匀采样（m/s 或 rad/s）。",
        "invalid": "广义位置或速度出现 NaN 时终止。",
        "time_out": f"训练 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s），评估和回放 {play.max_episode_steps:,} 个控制步（{play.max_episode_seconds:g} s）后截断。",
        "low_head": f"头部中心低于 {stops['low_head'].params['minimum']:g} m 时终止。",
        "tilted": f"躯干倾角余弦小于 {stops['tilted'].params['minimum']:g} 时终止。",
        "excessive_speed": f"任一广义速度的绝对值超过 {stops['excessive_speed'].params['limit']:g} 时终止。",
        "head_height": "头部中心高度（m）。",
        "upright": "躯干向上轴与世界竖直方向夹角的余弦。",
        "horizontal_speed": "全身质心的水平速率（m/s）。",
        "action_rate": "当前与上一控制步的原始策略动作差的平方和。",
        "balance": "头高、躯干直立度与静止程度的乘积，终止步为 0。",
    }
    if "travel" in cfg.rewards:
        params = cfg.rewards["travel"].params
        running = cfg.rewards["travel"].func.__name__ == "run"
        motion = "奔跑" if running else "行走"
        descriptions["motors"] += (
            f"关节限位前叠加左右相差半周期的抬腿参考，前半周期从零逐渐加入。"
            f"髋、踝俯仰反向摆动（幅度 {servo.swing:g} rad），各补偿一半膝屈曲（峰值 {servo.flexion:g} rad）。"
            f"右肩与右肘参考角为 {servo.arm_pose} rad，左肩镜像，肩关节与同侧腿反向摆动（幅度 {servo.arm_swing:g} rad）。"
        )
        descriptions.update(
            {
                "forward_speed": "全身质心沿世界 X 轴的速度（m/s）。",
                "lateral_speed": "全身质心沿世界 Y 轴的速度（m/s）。",
                "stand": "头高与躯干直立度的乘积，终止步为零。",
                "travel": "姿态得分乘以水平速度跟踪得分。",
            }
        )
        weights = {k: r.weight * cfg.ctrl_dt for k, r in cfg.rewards.items()}
        components = [
            [
                "站姿",
                f"{weights['stand']:g}",
                f"P = clip(h / {params['height']:g}, 0, 1)² × max(cos θ, 0)",
                "头部高度 h（m），躯干倾角 θ。",
            ],
            [
                motion,
                f"{weights['travel']:g}",
                f"P × clip(vₓ / {params['speed']:g}, 0, 1) / (1 + (vᵧ / {params['width']:g})²)"
                if running
                else f"P / (1 + ((vₓ − {params['speed']:g})² + vᵧ²) / {params['width']:g}²)",
                "全身质心的前进和侧向速度（m/s）。",
            ],
            ["动作变化", f"{weights['action_rate']:g}", "Σᵢ (aᵢ − aᵢ,前)²", "在 21 路原始动作上求和。"],
        ]
        total = f"{weights['stand']:g} × 站姿 + {weights['travel']:g} × {motion} − {abs(weights['action_rate']):g} × 动作变化"
        if "support_motion" in weights:
            descriptions["support_motion"] = "脚与地面接触时限制水平移动。"
            components.append(
                [
                    "支撑脚移动",
                    f"{weights['support_motion']:g}",
                    "Σ log(1 + v²)",
                    "对当前接触地面的脚求和，v 为水平速率（m/s）。",
                ]
            )
            total += f" − {abs(weights['support_motion']):g} × 支撑脚移动"
        return _design(cfg, descriptions, observations, components, total)
    params = cfg.rewards["balance"].params
    components = [
        ["头部高度", "乘数", f"clip(h / {params['height']:g}, 0, 1)²", "h 为头部中心高度（m）。"],
        ["直立度", "乘数", "max(cos θ, 0)", "θ 为躯干倾角。"],
        ["静止程度", "乘数", f"1 / (1 + (v / {params['scale']:g})²)", "v 为质心水平速率（m/s）。"],
    ]
    rate = cfg.rewards["action_rate"].weight * cfg.ctrl_dt
    components.append(["动作变化", f"{rate:g}", "Σᵢ (aᵢ − aᵢ,前)²", "在 21 路原始动作上求和。"])
    return _design(
        cfg, descriptions, observations, components, f"头部高度得分 × 直立度 × 静止程度 − {abs(rate):g} × 动作变化"
    )


def ball_design(cfg) -> dict:
    observations = [
        ["关节角度", "joint_angles", 16, "根、肩、肘、腕、食指、食指尖、拇指、拇指尖，每个关节依次取正弦、余弦。"],
        ["关节角速度", "joint_velocity", 8, "与角度同序的关节角速度（rad/s）。"],
        ["手部触觉", "touch", 5, "手掌、食指、拇指和两指尖的传感器读数分别取 log(1 + 读数)。"],
        ["球的位置", "ball_position", 2, "球心世界 X、Z 坐标（m）。"],
        ["球的速度", "ball_velocity", 3, "X、Z 平移速度（m/s）和绕 Y 轴角速度（rad/s）。"],
        ["抓取偏移", "to_ball", 2, "球心减去夹爪抓取点的 X、Z 坐标（m）。"],
        ["目标偏移", "to_target", 2, "目标中心减去球心的 X、Z 坐标（m）。"],
    ]
    play = cfg.for_play()
    height = cfg.metrics["lifted"].params["min_height"]
    descriptions = {
        "motors": "依次控制根、肩、肘、腕、夹爪五路电机，裁剪到各自控制范围 [−1, 1]。",
        **{f"policy.{term}": f"{size} 维。{text}" for _, term, size, text in observations},
        "target": "sim_reset · 目标 X 在 ±0.4 m，Z 在 0.1 至 0.4 m 内均匀采样。",
        "ball": "sim_reset · 球心 X 在 ±0.4 m，Z 在 0.2 至 0.7 m 内均匀采样，初始转角均匀覆盖一圈。",
        "invalid": "广义位置或速度出现 NaN 时提前终止。",
        "invalid_touch": "任一手部触觉读数出现 NaN 时终止。",
        "time_out": f"训练 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s），评估和回放 {play.max_episode_steps:,} 个控制步（{play.max_episode_seconds:g} s）后截断。",
        "arm_speed_sq": "根、肩、肘、腕四关节角速度的平方均值（rad²/s²），不含夹爪。",
        "grasp_distance": "抓取点到球心的平面距离（m）。",
        "distance": "球心到目标的平面距离（m）。",
        "lifted": f"球心高于桌面或斜坡 {height:g} m 且手部与球接触。",
        "action_rate": "抑制相邻控制步的动作突变。",
        "reach": "抓取点接近球心，终止步为 0。",
        "lift": "手部接触离地的球，终止步为 0。",
        "deliver": "在接触并抬起时鼓励将球送向目标，终止步为 0。",
    }
    weights = {k: v.weight * cfg.ctrl_dt for k, v in cfg.rewards.items()}
    components = [
        ["动作变化", f"{weights['action_rate']:g}", "Σᵢ (aᵢ − aᵢ,前)²", "在裁剪前的五路策略动作上求和。"],
        [
            "接近",
            f"{weights['reach']:g}",
            f"exp(−r / {cfg.rewards['reach'].params['scale']:g})",
            "r 是抓取点到球心的距离（m）。",
        ],
        ["抬起", f"{weights['lift']:g}", "I", f"球心高于桌面或斜坡 {height:g} m 且与手接触时 I = 1，否则为 0。"],
        [
            "送达",
            f"{weights['deliver']:g}",
            f"I × exp(−d / {cfg.rewards['deliver'].params['scale']:g})",
            "d 是球心到目标的距离（m）。",
        ],
    ]
    total = " + ".join(f"{row[1]} × {row[0]}" for row in components)
    return _design(cfg, descriptions, observations, components, total)


def finger_design(cfg) -> dict:
    observations = [
        ["手指角度", "joint_position", 2, "近端、远端关节相对默认姿态的角度（rad）。"],
        ["转子方向", "tip_offset", 2, "转子末端标记相对转轴的 X、Z 偏移（m）。"],
        ["手指角速度", "joint_velocity", 2, "近端、远端关节角速度（rad/s）。"],
        ["转子角速度", "hinge_velocity", 1, "转轴原始角速度（rad/s），目标方向为负。"],
        ["指尖触觉", "touch", 2, "两侧触觉读数分别取 log(1 + 读数)。"],
    ]
    turning = "turn" in cfg.rewards
    if turning:
        observations.extend(
            [
                ["目标偏移", "target_offset", 2, "目标相对于转轴的 X、Z 偏移（m）。"],
                ["边界距离", "gap", 1, "标记到目标中心的距离减去目标半径（m），目标内为负。"],
            ]
        )
        observations[3][3] = "转轴角速度（rad/s）。"
    descriptions = {
        "motors": "按近端、远端顺序直接控制两个电机，控制范围均为 [−1, 1]。",
        **{f"policy.{term}": f"{size} 维。{text}" for _, term, size, text in observations},
        "pose": "sim_reset · 手指在关节限位内、转轴在 ±π 内均匀采样，选取指尖避开转子的姿态。",
        "invalid": "广义位置或速度出现 NaN 时提前终止。",
        "time_out": f"经过 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s）后超时截断。",
    }
    if turning:
        params = cfg.rewards["turn"].params
        radius = params["radius"]
        play = cfg.for_play()
        descriptions.update(
            time_out=f"训练 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s），评估和回放 {play.max_episode_steps:,} 个控制步（{play.max_episode_seconds:g} s）后截断。",
            target="sim_reset · 沿转子末端的圆形轨迹均匀采样目标方位。",
            distance="转子末端到目标中心的 XZ 平面距离（m）。",
            on_target=f"末端进入目标半径 {radius:g} m 的时间占比。",
            turn="进入目标后得满分，超出边界后按距离指数衰减，终止步为 0。",
        )
        formula = f"exp(−max(d − {radius:g}, 0) / {params['margin']:g})"
        if "initial_radius" in params:
            note = (
                f"训练前 {params['start_step']:,} 步容差 R 为 {params['initial_radius']:g} m，随后用 "
                f"{params['duration']:,} 步线性降至 {radius:g} m。评估与回放始终为 {radius:g} m。"
            )
            descriptions["turn"] += note
            descriptions["policy.gap"] += "使用与奖励一致的容差 R。"
            observations[-1][-1] = "末端到目标中心的距离减去当前容差 R（m）。"
            formula = f"exp(−max(d − R, 0) / {params['margin']:g})"
        components = [["转向目标", "1", formula, "d 为转子末端到目标中心的平面距离（m）。"]]
        approach = cfg.rewards["approach"]
        weight = approach.weight * cfg.ctrl_dt
        descriptions["approach"] = "鼓励指尖靠近转轴，终止步为 0。"
        components.append(
            [
                "接近转轴",
                f"{weight:g}",
                f"exp(−r / {approach.params['scale']:g})",
                "r 为两侧触点到转轴的最小平面距离（m）。",
            ]
        )
        return _design(cfg, descriptions, observations, components, f"转向目标 + {weight:g} × 接近转轴")
    goal = cfg.rewards["spin"].params["goal"]
    descriptions["spin_speed"] = "转轴角速度取负，目标方向为正（rad/s）。"
    descriptions["spin"] = f"仅目标方向得分，达到 {goal:g} rad/s 得满分，终止步为 0。"
    formula = f"clip(−ω / {goal:g}, 0, 1)"
    components = [["有向转速", "1", formula, "ω 为原始转轴角速度（rad/s）。"]]
    return _design(cfg, descriptions, observations, components, formula)


def hopper_design(cfg) -> dict:
    height = cfg.rewards["forward" if "forward" in cfg.rewards else "standing"].params["height"]
    play = cfg.for_play()
    observations = [
        ["根部姿态", "root_pose", 2, "竖直位移（m）和俯仰角（rad），不含前进位置。"],
        ["关节角度", "joint_position", 4, "腰、髋、膝、踝相对默认姿态的角度（rad）。"],
        ["根部速度", "root_velocity", 3, "前进速度、竖直速度（m/s）和俯仰角速度（rad/s）。"],
        ["关节速度", "joint_velocity", 4, "与关节角度同序的角速度（rad/s）。"],
        ["足部触觉", "touch", 2, "脚尖、脚跟传感器分别取 log(1 + 读数)。"],
    ]
    descriptions = {
        "motors": "按腰、髋、膝、踝顺序控制四个电机。模型控制范围 [−1, 1]。",
        **{f"policy.{term}": f"{size} 维。{text}" for _, term, size, text in observations},
        "standing": "相对高度得分乘以直立度，终止步为 0。",
        "pose": "sim_reset · 根部位移和俯仰角归零，腰、髋、膝、踝角度在各自关节限位内均匀采样。",
        "invalid": "广义位置或速度出现 NaN 时提前终止。",
        "time_out": f"训练 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s），评估和回放 {play.max_episode_steps:,} 个控制步（{play.max_episode_seconds:g} s）后超时截断。",
        "excessive_velocity": f"髋、膝、踝的角速度向量二范数超过 {cfg.terminations['excessive_velocity'].params['limit']:g} rad/s 时终止。",
        "invalid_touch": "任一足部触觉传感器出现 NaN 时终止。",
        "forward_speed": "躯干子树质心沿世界 X 轴的速度（m/s）。",
        "torso_height": "躯干世界高度（m）。",
        "relative_height": "躯干高度减去脚部高度（m）。",
        "upright": "躯干俯仰角的余弦。",
        "foot_contact": "脚尖或脚跟触觉读数大于零。",
    }
    components = [
        ["相对高度", "乘数", f"clip(h / {height:g}, 0, 1)²", "h 为躯干相对于脚的高度（m）。"],
        ["直立度", "乘数", "(1 + cos θ) / 2", "θ 为躯干俯仰角。"],
    ]
    total = "相对高度得分 × 直立度"
    if "forward" in cfg.rewards:
        goal = cfg.rewards["forward"].params["goal"]
        cutoff = cfg.terminations["fallen"].params
        descriptions["fallen"] = (
            f"起步 {cutoff['start_step'] * cfg.ctrl_dt:g} 秒后，躯干世界高度小于 {cutoff['height']:g} m 时提前终止。"
        )
        descriptions["forward"] = f"站姿得分乘以前进速度得分，速度达到 {goal:g} m/s 时速度得分为 1。"
        base = cfg.rewards["standing"].weight * cfg.ctrl_dt
        motion = cfg.rewards["forward"].weight * cfg.ctrl_dt
        components.extend(
            [
                ["站姿", f"{base:g}", "1", "没有前进速度时仍能通过起身得分。"],
                ["前进速度", f"{motion:g}", f"clip(v / {goal:g}, 0, 1)", "v 为前进速度（m/s），仅作用于 forward。"],
            ]
        )
        total += f" × ({base:g} + {motion:g} × 前进速度得分)"
    return _design(cfg, descriptions, observations, components, total)


def cheetah_design(cfg) -> dict:
    speed = cfg.rewards["speed"].params["goal"]
    pose = cfg.rewards["height_cost"].params
    observations = [
        ["根部姿态", "root_pose", 2, "根部竖直位移（m）和俯仰角（rad），不含前进位置。"],
        ["关节角度", "joint_position", 6, "相对模型默认角度，后腿在前，两腿各按大腿、小腿和脚排列（rad）。"],
        ["根部速度", "root_velocity", 3, "前进速度、竖直速度（m/s）和俯仰角速度（rad/s）。"],
        ["关节速度", "joint_velocity", 6, "与关节角度同序的角速度（rad/s）。"],
    ]
    descriptions = {
        "motors": "后腿在前，两腿各按大腿、小腿和脚排列。模型控制范围 [−1, 1]。",
        **{f"policy.{term}": f"{size} 维。{text}" for _, term, size, text in observations},
        "speed": f"前进速度达到 {speed:g} m/s 时得满分。",
        "height_cost": f"躯干偏离 {pose['height']:g} m 的高度代价。",
        "pitch": f"sim_reset · 根部俯仰角在 ±{cfg.events['pitch'].params['span']:g} rad 内均匀采样。",
        "legs": f"sim_reset · 每个关节在 ±{cfg.events['legs'].params['span']:g} rad 与各自限位的交集内均匀采样。",
        "invalid": "广义位置或速度出现 NaN 时提前终止。",
        "time_out": f"经过 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s）后超时截断并自动重置。",
        "forward_speed": "躯干子树质心沿世界 X 轴的速度（m/s）。",
        "torso_height": "躯干世界高度（m）。",
        "upright": "躯干俯仰角余弦。",
    }
    motion = f"clip(v / {speed:g}, 0, 1)"
    cost = f"min(1, {pose['scale']:g}(h − {pose['height']:g})²)"
    components = [["速度", "1", motion, descriptions["speed"]], ["高度代价", "−1", cost, descriptions["height_cost"]]]
    return _design(cfg, descriptions, observations, components, motion + " − " + cost)


def lqr_design(cfg, count: int, controlled: str) -> dict:
    goal = cfg.metrics["success"].params
    position = cfg.terminations["position_limit"].params
    velocity = cfg.terminations["speed_limit"].params
    radius = cfg.events["pose"].params["radius"]
    observations = [
        ["关节位置", "joint_position", count, f"q0 至 q{count - 1} 相对默认位置的水平位移（m）。"],
        ["关节速度", "joint_velocity", count, "与位移同序的水平速度（m/s）。"],
    ]
    descriptions = {
        "motors": f"沿水平轴驱动 {controlled}，每个电机输入裁剪至 [−1, 1]。",
        **{f"policy.{term}": f"{size} 维。{text}" for _, term, size, text in observations},
        "alive": "每步常数，避免策略通过提前越界减少累计代价。",
        "position": "位移向量的二次代价。",
        "velocity": "速度向量的二次代价。",
        "control": "电机实际控制量的二次代价。",
        "pose": f"sim_reset · 高斯向量归一化后乘 {radius:g} m，速度归零。",
        "invalid": "广义位置或速度出现 NaN 时提前终止。",
        "time_out": f"经过 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s）后超时截断并自动重置。",
        "position_limit": f"任意质块位移绝对值超过 {position['limit']:g} m 时终止。",
        "speed_limit": f"第 {velocity['start_step']} 步起，任意质块速度绝对值超过 {velocity['limit']:g} m/s 时终止。",
        "position_norm": "位移向量的二范数（m）。",
        "velocity_norm": "速度向量的二范数（m/s）。",
        "success": f"位置范数 ≤ {goal['pos_tol']:g} m 且速度范数 ≤ {goal['vel_tol']:g} m/s，达到后继续控制。",
    }
    components = [
        [label, f"{cfg.rewards[name].weight * cfg.ctrl_dt:g}", formula, descriptions[name]]
        for name, label, formula in [
            ("alive", "存活", "1"),
            ("position", "位置", "½ ‖q‖²"),
            ("velocity", "速度", "½ ‖v‖²"),
            ("control", "控制", "½ ‖u‖²"),
        ]
    ]
    total = f"1 − ½ (‖q‖² + {-cfg.rewards['velocity'].weight * cfg.ctrl_dt:g} ‖v‖² + {-cfg.rewards['control'].weight * cfg.ctrl_dt:g} ‖u‖²)"
    return _design(cfg, descriptions, observations, components, total)


def point_design(cfg) -> dict:
    radius = cfg.events["track"].params["radius"]
    steps = cfg.terminations["success"].params["steps"]
    params = cfg.rewards["velocity_cost"].params
    formula = "log(1 + ‖v* − v‖²)"
    target = f"v* = {params['speed']:g} Δ / max(d, {params['braking_distance']:g})，Δ 为目标偏移，d 为偏移长度，v 为质点速度。"

    observations = [
        [
            "目标偏移",
            "target_delta",
            2,
            "目标中心减去质心位置，取世界坐标系 X、Y 两分量（m）。",
        ],
        ["质点速度", "velocity", 2, "沿 X、Y 轴的平移速度（m/s）。"],
    ]
    descriptions = {
        "motors": "X、Y 两个力控制量，分别裁剪至 [−1, 1]，电机增益为 10。",
        **{f"policy.{term}": f"{size} 维。{text}" for _, term, size, text in observations},
        "velocity_cost": "跟踪指向目标的速度，接近时线性减速，扣除速度误差代价。",
        "point_pose": f"sim_reset · 质点沿两轴独立均匀采样，范围 ±{cfg.events['point_pose'].params['span']:g} m。",
        "target": f"sim_reset · 目标沿两轴独立均匀采样，范围 ±{cfg.events['target'].params['span']:g} m。",
        "clear": "episode_reset · 仅清空重置行的连续停留计数。",
        "track": f"post_physics · 质心到目标中心距离小于 {radius:g} m 时累计一步，离开即归零。",
        "invalid": "广义位置或速度出现 NaN 时提前终止。",
        "time_out": f"经过 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s）后超时截断并自动重置。",
        "success": f"连续停留 {steps} 步（{steps * cfg.ctrl_dt:g} s）时成功终止。",
        "distance": "质心到目标中心的平面距离 d（m）。",
        "held_target": "回合末是否达到连续停留要求。",
    }
    components = [["速度误差", "−1", formula, target]]
    return _design(cfg, descriptions, observations, components, "−" + formula)


def reacher_design(cfg) -> dict:
    goal = cfg.metrics["on_target"].params["radius"]
    reset = cfg.events["target"].params
    radius = cfg.rewards["reach"].params["radius"]
    formula = f"clip(2 − d / {radius:g}, 0, 1)"
    observations = [
        ["关节位置", "joint_position", 2, "肩、腕关节相对模型默认位姿的角度（rad）。"],
        ["目标偏移", "target_delta", 2, "目标中心减去末端位置，取世界坐标系 X、Y 两分量（m）。"],
        ["关节速度", "joint_velocity", 2, "肩、腕关节角速度（rad/s）。"],
    ]
    descriptions = {
        "motors": "按肩、腕顺序输入两维电机控制量，模型控制范围均为 [−1, 1]。",
        **{f"policy.{term}": f"{size} 维。{text}" for _, term, size, text in observations},
        "reach": "平面距离容差得分，终止步为 0。",
        "arm_pose": "sim_reset · 肩关节在 [−π, π] 内均匀采样，腕关节在模型限位内均匀采样。",
        "target": f"sim_reset · 目标 X 在 ±{reset['extent']:g} m 内均匀采样，Y 固定为 {reset['y']:g} m。",
        "invalid": "广义位置或速度出现 NaN 时提前终止。",
        "time_out": f"经过 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s）后超时截断并自动重置。",
        "distance": "末端到目标中心的平面距离 d（m）。",
        "on_target": f"平面距离不超过 {goal:g} m 的时间占比。",
    }
    components = [["触达", "1", formula, "d 为末端到目标中心的平面距离（m），进入目标后得满分。"]]
    return _design(cfg, descriptions, observations, components, formula)


def _design(cfg, descriptions: dict, observations: list, components: list, total: str) -> dict:
    policy = {f"{group}.{key}": term for group, terms in cfg.observations.items() for key, term in terms.items()}
    managers = [
        ("动作", "actions", cfg.actions),
        ("观测", "observations", policy),
        ("奖励", "rewards", cfg.rewards),
        ("重置", "events", cfg.events),
        ("终止", "terminations", cfg.terminations),
        ("指标", "metrics", cfg.metrics),
    ]
    settings = []
    for label, manager, terms in managers:
        for name, term in terms.items():
            implementation = type(term).__name__ if manager == "actions" else term.func.__name__
            detail = descriptions[name]
            if manager == "rewards":
                detail = f"权重 {term.weight:g} · {detail}"
            elif manager == "terminations":
                detail = ("truncated" if term.time_out else "terminated") + " · " + detail
            elif manager == "metrics":
                detail = f"{term.reduce} · {detail}"
            settings.append([label, manager, name, detail, implementation])
    simulation = (
        f"控制 {1 / cfg.ctrl_dt:g} Hz（{cfg.ctrl_dt * 1000:g} ms） · "
        f"仿真 {cfg.sim.dt * 1000:g} ms × {cfg.sim_substeps} 子步 · 回合 {cfg.max_episode_seconds:g} s"
    )
    play = cfg.for_play()
    if play.max_episode_steps != cfg.max_episode_steps:
        simulation += f"（训练） / {play.max_episode_seconds:g} s（评估）"
    return {
        "observations": observations,
        "reward": {
            "term": " + ".join(cfg.rewards),
            "components": components,
            "total": total,
            "scale": " · ".join(
                f"{name} 权重 {term.weight:g} × {cfg.ctrl_dt:g} s = {term.weight * cfg.ctrl_dt:g}"
                for name, term in cfg.rewards.items()
            ),
        },
        "environment": settings,
        "simulation": simulation,
    }


def quad_design(cfg) -> dict:
    play = cfg.for_play()
    motor = cfg.actions["motors"]
    observations = [
        [
            "关节角度",
            "joint_position",
            16,
            "前左、前右、后右、后左，每腿按髋偏航、髋俯仰、膝、踝排列，均为相对参考姿态的弧度值。",
        ],
        ["关节角速度", "joint_velocity", 16, "与关节角度顺序相同，单位 rad/s。"],
        ["重力方向", "gravity", 3, "世界向下单位向量在躯干坐标系中的分量。"],
        ["躯干角速度", "angular_velocity", 3, "躯干坐标系中的角速度（rad/s）。"],
    ]
    fetch = "to_ball" in cfg.observations["policy"]
    frame = "躯干" if fetch else "世界"
    observations.extend(
        [
            ["躯干线速度", "velocity", 3, f"{frame}坐标系中的线速度（m/s）。"],
            ["躯干高度", "height", 1, "躯干中心的世界高度（m）。"],
        ]
    )
    if fetch:
        observations.append(["上一步动作", "previous_action", 3, "上一个控制步的前进、侧移和转向修正指令。"])
    else:
        observations.extend(
            [
                ["上一步动作", "previous_action", 12, "上一个控制步的原始策略动作，按每腿偏航、抬升、伸展排列。"],
                ["躯干朝向", "heading", 2, "躯干前向轴在世界 X、Y 轴上的分量。"],
            ]
        )
    observations.append(["步态相位", "phase", 2, f"步态相位角的正弦、余弦。周期 {motor.period * cfg.ctrl_dt:g} s。"])
    if fetch:
        observations.extend(
            [
                ["球的相对位置", "to_ball", 3, "从躯干指向球心的向量，躯干坐标系（m）。"],
                ["球线速度", "ball_velocity", 3, "球的世界线速度在躯干坐标系中的分量（m/s）。"],
                ["球角速度", "ball_spin", 3, "球的世界角速度在躯干坐标系中的分量（rad/s）。"],
                ["目标相对位置", "to_target", 3, "从球心指向目标标记的向量，躯干坐标系（m）。"],
            ]
        )
    if "origin" in cfg.observations["policy"]:
        observations.append(["原点方向", "origin", 3, "从躯干到场地原点的三维向量，以躯干坐标表示（m）。"])
    if "terrain" in cfg.observations["policy"]:
        spacing = cfg.observations["policy"]["terrain"].params["spacing"]
        observations.append(
            [
                "地形净空",
                "terrain",
                12,
                f"躯干高度减去地面高度（m），间隔 {spacing:g} m。以朝向为准，后方、当前、前方一格及两格各取左中右三点。",
            ]
        )
    stops = cfg.terminations
    descriptions = {
        **{f"policy.{term}": f"{size} 维。{text}" for _, term, size, text in observations},
        "invalid": "广义位置或速度出现 NaN 时终止。",
        "low_body": f"躯干低于 {stops['low_body'].params['minimum']:g} m 时终止。",
        "tilted": f"躯干倾角余弦低于 {stops['tilted'].params['minimum']:g} 时终止。",
        "time_out": f"训练 {cfg.max_episode_steps:,} 个控制步（{cfg.max_episode_seconds:g} s），评估和回放 {play.max_episode_steps:,} 个控制步（{play.max_episode_seconds:g} s）后截断。",
        "forward_speed": "躯干在世界 X 轴的速度（m/s）。",
        "lateral_speed": "躯干在世界 Y 轴的速度（m/s）。",
        "torso_height": "躯干中心世界高度（m）。",
        "upright": "躯干向上轴与世界竖直方向夹角的余弦。",
        "track_speed": "保持直立并跟踪目标速度，终止步计零。",
        "smooth": "相邻控制步的原始策略动作差的平方和。",
    }
    if fetch:
        return fetch_design(cfg, descriptions, observations)
    span = cfg.events["joints"].params["span"]
    descriptions["joints"] = (
        f"sim_reset · 偏航均匀扰动 ±{span:g} rad，髋俯仰和膝各 ±{span / 2:g} rad，踝取后二者和的相反数。"
    )
    descriptions["motors"] = (
        f"按前左、前右、后右、后左顺序，每腿偏航、抬升、伸展三路。对角腿同相，偏航余弦幅度 {motor.front.swing:g}，抬升 {motor.front.preload:g} ± {motor.front.lift:g}（正弦相位滞后 {motor.lag:g} rad），伸展参考为 0。叠加裁剪到 [−1, 1] 的动作 × {motor.scale:g}，再限制到执行器范围。"
    )
    if motor.phase_lead:
        descriptions["motors"] = (
            f"前左、前右、后右、后左各三路。对角腿同号，前后腿相位分别加减 {motor.phase_lead:g} rad。"
            f"左右镜像偏航，前后偏置 {motor.front.yaw_offset:g}/{motor.rear.yaw_offset:g}，余弦幅度 {motor.front.swing:g}/{motor.rear.swing:g}。"
            f"抬升偏置 {motor.front.preload:g}/{motor.rear.preload:g}，正弦幅度 {motor.front.lift:g}/{motor.rear.lift:g}，滞后 {motor.lag:g} rad。"
            f"伸展偏置 {motor.front.extension:g}/{motor.rear.extension:g}，正余弦系数 {motor.extend_sin:g}/{motor.extend_cos:g}。"
            f"将参考裁剪至 [−1, 1]，前 {motor.ramp_steps} 步乘以 √(步数 / {motor.ramp_steps})，随后保持全幅。"
            f"叠加裁剪到 [−1, 1] 的动作 × {motor.scale:g}，再限制到执行器范围。"
        )
    weight = cfg.rewards["smooth"].weight * cfg.ctrl_dt
    smooth = ["动作变化", f"{weight:g}", "Σᵢ (aᵢ − aᵢ,前)²", "12 路原始动作的变化量。"]
    if "escaped" in stops:
        descriptions.update(
            escaped=f"水平距离达到 {stops['escaped'].params['radius']:g} m 时结束。",
            radial_distance="躯干到场地中心的水平距离（m）。",
        )
    if "heading_reset" in cfg.events:
        descriptions["heading_reset"] = (
            f"sim_reset · 仅训练时躯干绕竖直轴在 ±{cfg.events['heading_reset'].params['span']:g} rad 内均匀扰动。"
        )
    params = cfg.rewards["track_speed"].params
    components = [
        [
            "速度跟踪",
            "1",
            f"max(cos θ, 0) / (1 + ((vₓ − {params['goal']:g})² + vᵧ²) / {params['width']:g}²)",
            "θ 为躯干倾角，速度单位 m/s。",
        ],
        smooth,
    ]
    return _design(cfg, descriptions, observations, components, f"速度跟踪 − {abs(weight):g} × 动作变化")


def fetch_design(cfg, descriptions: dict, observations: list) -> dict:
    motor = cfg.actions["motors"]
    pose = cfg.events["pose"].params
    radius = cfg.events["track"].params["radius"]
    hold = cfg.terminations["delivered"].params["steps"]
    bonus = cfg.rewards["delivery"].weight * cfg.ctrl_dt
    smooth = cfg.rewards["smooth"].weight * cfg.ctrl_dt
    descriptions.update(
        motors=(
            f"参考步态先绕到球后，朝目标对齐再推进。前进、向左两路修正幅度 {motor.translation:g}，转向修正幅度 {motor.turn:g}，"
            "原始动作裁剪到 [−1, 1]，平移和转向幅度上限分别为 0.62 和 0.26。按对角腿相位控制偏航。"
            f"抬升偏置 {motor.preload:g}、幅度 {motor.lift:g}、相位滞后 {motor.lag:g} rad，伸展目标 {motor.extension:g}。"
        ),
        pose=f"sim_reset · 躯干和球在中心 ±{pose['extent']:g} m 范围采样，随机朝向。球距躯干超过 1.5 m，距目标至少 {pose['clearance']:g} m。",
        clear="episode_reset · 清零当前回合的连续入圈步数。",
        track=f"post_physics · 球心水平距离小于 {radius:g} m 时累加步数，离开即清零。",
        delivered=f"连续入圈 {hold} 步（{hold * cfg.ctrl_dt:g} s）即结束。",
        progress="球速在球心指向目标的水平方向上的投影，限制在 ±1.5 m/s。",
        delivery="满足连续入圈要求的终止步奖励一次。",
        ball_goal_distance="球心到目标的水平距离（m）。",
        touch="本回合躯干或腹部是否触球。",
        held_target="回合结束时是否满足连续入圈要求。",
    )
    components = [
        ["推进", "1", "clip(v球 · ê目标, −1.5, 1.5)", "正值表示靠近目标，负值表示远离。"],
        ["送达", f"{bonus:g}", f"1[连续入圈 ≥ {hold} 步]", "达标当步结束回合。"],
        ["动作变化", f"{smooth:g}", "Σᵢ (aᵢ − aᵢ,前)²", "三路策略动作变化量。"],
    ]
    return _design(cfg, descriptions, observations, components, f"推进 + {bonus:g} × 送达 − {abs(smooth):g} × 动作变化")
