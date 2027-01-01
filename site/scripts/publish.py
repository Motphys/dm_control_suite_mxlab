"""Publish a verified training run, matching its best physical score to a real replay."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from environment import environment_design
from record_play import record
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from dmcontrol_mxlab.evaluation import cheetah, hopper, humanoid
from dmcontrol_mxlab.evaluation.acceptance import CRITERIA, Assessment, assess, quality
from dmcontrol_mxlab.evaluation.finger import SPIN_RAD_S
from dmcontrol_mxlab.evaluation.lqr import TOLERANCES
from dmcontrol_mxlab.evaluation.target import (
    ARM_RMS_LIMIT_RAD_S,
    BALL_HOLD_SECONDS,
    BALL_RADIUS_M,
    HOLD_SECONDS,
    POINT_HOLD_SECONDS,
    RADIUS_M,
)
from dmcontrol_mxlab.evaluation.walker import HEIGHT_M, MAX_DRIFT, MAX_PITCH_DEG, TARGET_SPEED

SITE = Path(__file__).resolve().parents[1] / "public"
TAGS = {
    "return": "episode/recent_return_mean",
    "speed": "env/step/forward_speed",
    "height": "env/step/torso_height",
}


def attach_timing(run: Path, rows: list[dict]) -> dict:
    timing = json.loads((run / "timing.json").read_text())
    for row in rows:
        row["wall_seconds"] = timing["checkpoints"][str(row["iteration"])]
    return timing


def verification_note(report: Assessment, run: Path, repeat: Path, metric: str) -> str:
    """Format evidence from the assessment using each run's actual checkpoint times."""
    if report.repeat is None:
        return ""
    primary, validation = [], []
    for folder, trial in ((run, report.primary), (repeat.parent, report.repeat)):
        times = json.loads((folder / "timing.json").read_text())["checkpoints"]
        train_seed = trial.best["train_seed"]
        peak = quality(trial.best)
        summary = f"训练种子 {train_seed} 的{metric}最高为 {peak:.2%}，"
        if trial.confirmed_at is None:
            summary += "未连续达标。"
        else:
            elapsed = times[str(trial.confirmed_at)]
            summary += f"第 {trial.confirmed_at} 轮首次确认连续达标，用时 {elapsed:.2f} 秒。"
        primary.append(summary)
        result = "未连续达标"
        if trial.validation_confirmed_at is not None:
            elapsed = times[str(trial.validation_confirmed_at)]
            result = f"第 {trial.validation_confirmed_at} 轮首次确认连续达标，用时 {elapsed:.2f} 秒"
        validation.append(f"复验初态 {trial.validation_seed} 下，训练种子 {train_seed} {result}。")
    return "".join(primary + validation)


def selection_text(task: str, fields: list[list[str]]) -> str:
    """Describe the same thresholds and tie-breaker used for offline verification."""
    rule = CRITERIA[task]
    labels = {"early_end": ("提前结束占比", "%"), "posture": ("姿态合格时间占比", "%")}
    labels.update({key: (title, unit) for key, title, unit in fields})
    conditions = []
    for limits, sign in ((rule.minimums, "≥"), (rule.maximums, "≤")):
        for key, limit in limits.items():
            title, unit = labels[key]
            value = f"{limit:.0%}" if unit == "%" else f"{limit:g} {unit}"
            conditions.append(f"{title} {sign} {value}")
    tie = labels[rule.tie_break][0]
    if rule.target_speed is not None:
        preference = f"{tie}更接近 {rule.target_speed:g} m/s"
    else:
        preference = f"{tie}更{'低' if rule.minimize else '高'}"
    if rule.primary != "at_goal":
        preference = f"{labels['at_goal'][0]}更高，再看{preference}"
    return (
        f"按{labels[rule.primary][0]}选优，同分时优先选择{preference}的检查点。"
        f"两个训练种子在两组初态上都须连续两次满足{'、'.join(conditions)}。"
    )


def replay(run: Path, best: dict, seed: int, poster_time: float) -> dict:
    task = best["task"]
    checkpoint = run / "checkpoints" / f"checkpoint_{best['iteration']}.pt"
    media = SITE / "media"
    (media / "videos").mkdir(parents=True, exist_ok=True)
    (media / "posters").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=media) as tmp:
        raw = Path(tmp) / "play.mp4"
        train_seed, iteration, fps, frames = record(task, checkpoint, raw, seed)
        if train_seed != best["train_seed"] or iteration != best["iteration"]:
            raise ValueError("Checkpoint does not match this evaluation")
        ffmpeg = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
        video = Path(tmp) / f"{task}.mp4"
        poster = Path(tmp) / f"{task}.jpg"
        subprocess.run([*ffmpeg, "-i", raw, "-c", "copy", "-movflags", "+faststart", video], check=True)
        subprocess.run(
            [*ffmpeg, "-ss", str(poster_time), "-i", video, "-frames:v", "1", "-q:v", "2", poster], check=True
        )
        # Check both outputs before replacing the previous replay at its stable URLs.
        if not video.stat().st_size or not poster.is_file() or not poster.stat().st_size:
            raise ValueError("Missing video or poster. Check the replay duration and poster time.")
        version = hashlib.sha256(video.read_bytes())
        version.update(poster.read_bytes())
        video = video.replace(media / "videos" / video.name)
        poster = poster.replace(media / "posters" / poster.name)
    return {
        "video": video.relative_to(SITE).as_posix(),
        "poster": poster.relative_to(SITE).as_posix(),
        "media_version": version.hexdigest()[:12],
        "play_seed": seed,
        "fps": fps,
        "seconds": frames / fps,
    }


def training_data(run: Path, rows: list[dict]) -> dict:
    timing = attach_timing(run, rows)
    events = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
    curves = {}
    tags = TAGS
    if rows[0]["task"] == "dm-quadruped-fetch":
        tags = {
            "return": TAGS["return"],
            "remaining": "env/episode/ball_goal_distance",
            "success": "env/episode/held_target",
        }
    elif rows[0]["task"] == "dm-quadruped-escape":
        tags = {"return": TAGS["return"], "radius": "env/episode/radial_distance", "height": TAGS["height"]}
    elif rows[0]["task"] in {"dm-humanoid-walk", "dm-humanoid-run"}:
        tags = {
            "return": TAGS["return"],
            "speed": "env/episode/forward_speed",
            "head_height": "env/episode/head_height",
        }
    elif rows[0]["task"] == "dm-humanoid-stand":
        tags = {
            "return": TAGS["return"],
            "head_height": "env/episode/head_height",
            "horizontal_speed": "env/episode/horizontal_speed",
        }
    elif rows[0]["task"] == "dm-manipulator-bring-ball":
        tags = {"return": TAGS["return"], "distance_cm": "env/episode/distance", "lifted": "env/episode/lifted"}
    elif rows[0]["task"] == "dm-finger-spin":
        tags = {"return": TAGS["return"], "spin": "env/episode/spin_speed"}
    elif rows[0]["task"] == "dm-reacher" or rows[0]["task"].startswith("dm-finger-turn-"):
        tags = {"return": TAGS["return"], "distance_cm": "env/episode/distance", "occupancy": "env/episode/on_target"}
    elif rows[0]["task"] == "point_mass":
        tags = {"return": TAGS["return"], "distance_cm": "env/episode/distance", "success": "env/episode/held_target"}
    elif rows[0]["task"] in TOLERANCES:
        tags = {
            "return": TAGS["return"],
            "position_norm": "env/episode/position_norm",
            "velocity_norm": "env/episode/velocity_norm",
        }
    for name, tag in tags.items():
        scale = 100 if name == "distance_cm" else 1
        points = [[e.step, e.value * scale, e.wall_time - timing["start"]] for e in events.Scalars(tag)]
        if not all(0 <= t <= timing["elapsed"] for _, _, t in points):
            raise ValueError(f"Scalar timestamps for {tag} outside the training run")
        curves[name] = points
    curves["score"] = [[e["iteration"], quality(e), e["wall_seconds"]] for e in rows]
    hardware = {k: v for k, v in timing.get("hardware", {}).items() if k in ("cpu", "gpu")}
    return {"hardware": hardware, "run_seconds": timing["elapsed"], "curves": curves}


def publish(run: Path, repeat: Path | None, seed: int, poster_time: float, comparison: str = "") -> None:
    manifest = SITE / "results.json"
    data = json.loads(manifest.read_text())
    report = assess(run, repeat)
    config = report.config
    task = config["task"]["env"]
    environment = environment_design(task)
    # Older timed runs include a design record. Check it before recording with the current code.
    for folder in (run, repeat.parent) if repeat else (run,):
        record_path = folder / "environment.json"
        if record_path.exists() and json.loads(record_path.read_text()) != environment:
            raise ValueError(f"Current environment differs from the training environment in {folder}")
    name = next(t["name"] for t in data["catalog"] if t["id"] == task)
    rows, best = report.primary.rows, report.primary.best
    training = training_data(run, rows)
    passed = report.passed
    note = f"视频仅展示一个初态（种子 {seed}）。"
    if task == "dm-quadruped-fetch":
        note = f"回放从种子 {seed} 开始，回合结束后自动更换初态。APPO 修正绕球和推进参考动作。"
    elif task == "dm-quadruped-escape":
        note = f"回放从种子 {seed} 开始，跑到距中心 30 m 处或翻倒后自动重置。"
    elif task == "point_mass":
        note = f"视频从种子 {seed} 开始，成功后自动重置并展示下一个目标。"
    iteration = best["iteration"]
    previous = next((row for row in data["results"] if row["id"] == task), None)
    if previous and previous["fields"][0][0] == CRITERIA[task].primary:
        previous_best = max(map(quality, previous["evaluations"]))
        # Re-evaluating the published run on unseen initial conditions can lower its score.
        same_run = previous["run_id"] == run.name
        if same_run and not training["hardware"]:
            training["hardware"] = previous.get("hardware", {})
        if not same_run and (passed, quality(best)) < (previous["passed"], previous_best):
            raise ValueError("This result would replace a stronger published run")
    entry = {
        "id": task,
        "name": name,
        "observations": environment["observations"],
        "reward": environment["reward"],
        "environment": environment["environment"],
        "simulation": environment["simulation"],
        "passed": passed,
        "status": "已达标" if passed else "验证中",
        "iteration": iteration,
        "batch": config["num_envs"] * config["algo"]["rollout_steps"],
        "run_id": run.name,
        "evaluations": rows,
        **training,
    }
    if task == "dm-quadruped-fetch":
        entry["description"] = "绕至球后，将球推进目标区"
        entry["fields"] = [
            ["at_goal", "送达成功率", "%"],
            ["touched", "触球率", "%"],
            ["completion_s", "平均耗时", "s"],
            ["early_end", "翻倒率", "%"],
        ]
        entry["definition"] = (
            "20 秒内躯干或腹部接触过球，球心水平投影连续 0.2 秒位于半径 0.4 m 的目标内，且机器人未翻倒。"
            "训练成功率只看连续入圈，评估另查实际接触和姿态。失败的初态按 20 秒计时。"
        )
    elif task == "dm-quadruped-escape":
        entry["description"] = "翻越山脊，跑出碗形地形"
        entry["fields"] = [
            ["at_goal", "逃离成功率", "%"],
            ["completion_s", "平均耗时", "s"],
            ["peak_radius_m", "平均最远半径", "m"],
            ["early_end", "摔倒或异常终止", "%"],
        ]
        entry["definition"] = (
            "从场地中心出发，20 秒内水平半径达到 30 m，且途中至少 80% 的时间躯干倾角不超过 35°。"
            "到达时必须保持平衡。失败的初态按 20 秒计时。"
        )
    elif task in {"dm-quadruped-walk", "dm-quadruped-run"}:
        entry["description"] = "四足交替行走"
        entry["fields"] = [
            ["at_goal", "步态合格窗口占比", "%"],
            ["speed_m_s", "平均向前速度", "m/s"],
            ["stepping", "四足迈步窗口占比", "%"],
            ["slip_m_s", "支撑脚平均速率", "m/s"],
        ]
        entry["definition"] = (
            "起步 2 秒后每 3 秒检查一次。平均前进速度 0.4 至 0.7 m/s，侧向速度均值的绝对值 ≤ 0.15 m/s，"
            "至少 90% 的时间躯干高 ≥ 0.4 m 且倾角 ≤ 20°。每只脚至少两次抬脚后落地，"
            "抬脚要求无接触且趾球中心高 ≥ 11 cm 持续 60 ms。至少 80% 的时间有脚支撑，"
            "连续接触的脚平均水平速率 ≤ 0.25 m/s。速度只统计完整窗口。"
        )
        if task == "dm-quadruped-run":
            entry["description"] = "四足腾空奔跑"
            entry["fields"][2] = ["flight", "腾空达标窗口占比", "%"]
            entry["definition"] = (
                "起步 2 秒后每 3 秒检查一次。平均前进速度 ≥ 4.5 m/s，侧向速度均值的绝对值 ≤ 0.6 m/s，"
                "至少 85% 的时间躯干高 ≥ 0.4 m 且倾角 ≤ 20°。每只脚至少三次抬脚后落地，"
                "抬脚要求无接触且趾球中心高 ≥ 11 cm 持续 60 ms。每窗至少三次四足同时离地 40 ms 后落地，"
                "连续接触的脚平均水平速率 ≤ 1.2 m/s。速度只统计完整窗口。"
            )
    elif task in {"dm-humanoid-walk", "dm-humanoid-run"}:
        entry["description"] = "双足交替向前走"
        entry["fields"] = [
            ["at_goal", "步态合格窗口占比", "%"],
            ["speed_m_s", "平均向前速度", "m/s"],
            ["alternating", "双脚交替窗口占比", "%"],
            ["slip_m_s", "支撑脚平均速率", "m/s"],
        ]
        entry["definition"] = (
            "起步 5 秒后每 4 秒检查一次。平均前进速度 0.8 至 1.5 m/s，平均侧向速度绝对值 ≤ 0.3 m/s，"
            "至少 85% 的时间头高 ≥ 1.3 m 且躯干倾角 ≤ 30°。双脚各有至少 15% 的时间领先 12 cm 以上，"
            "各从离地状态落地至少两次。离地要求无接触且脚部原点高 ≥ 6 cm 持续 60 ms。"
            "至少 70% 的时间有脚支撑，连续接触的脚平均水平速率 ≤ 0.35 m/s。速度只统计完整窗口。"
        )
        if task == "dm-humanoid-run":
            entry["description"] = "交替腾空奔跑"
            entry["fields"][2] = ["flight", "腾空达标窗口占比", "%"]
            entry["definition"] = (
                "起步 5 秒后每 4 秒检查一次。平均前进速度 ≥ 4 m/s，平均侧向速度绝对值 ≤ 0.6 m/s，"
                "至少 80% 的时间头高 ≥ 1.2 m 且躯干倾角 ≤ 40°。每个窗口双脚同时离地至少 40 ms 后重新落地至少三次。"
                "各脚分别完成两次抬脚再落地，有至少 15% 的时间领先另一只脚 12 cm。抬脚要求无接触且脚部原点高 ≥ 6 cm 持续 60 ms。"
                "连续接触的脚平均水平速率 ≤ 1.2 m/s。速度只统计完整窗口。"
            )
    elif task == "dm-humanoid-stand":
        entry["description"] = "双足原地站稳"
        entry["fields"] = [
            ["at_goal", "站稳时间占比", "%"],
            ["longest_seconds", "最长连续站稳均值", "秒"],
            ["posture", "姿态合格占比", "%"],
            ["early_end", "提前结束占比", "%"],
        ]
        entry["definition"] = (
            f"头部高度 ≥ {humanoid.HEAD_M:g} m 且躯干倾角 ≤ {humanoid.TILT_DEG:g}° 时姿态合格。"
            f"质心水平速率同时 ≤ {humanoid.DRIFT_M_S:g} m/s 才计为站稳。首回合提前结束后的步数计零。"
        )
    elif task == "dm-manipulator-bring-ball":
        entry["description"] = "抬球送达并稳定持球"
        entry["fields"] = [
            ["stable_delivery", "稳定送达率", "%"],
            ["at_goal", "送达成功率", "%"],
            ["occupancy", "送达时间占比", "%"],
            ["arm_rms_rad_s", "送达后关节角速度 RMS", "rad/s"],
        ]
        entry["definition"] = (
            f"手部与球接触，球心高于桌面或斜坡 4 cm 以上，且球心距目标不超过 {BALL_RADIUS_M * 100:g} cm，"
            f"连续 {BALL_HOLD_SECONDS:g} 秒算送达。从首次确认送达的下一步起，须再保持至少 {BALL_HOLD_SECONDS:g} 秒并持续到回合结束，"
            f"期间根、肩、肘、腕四关节角速度的均方根（RMS）≤ {ARM_RMS_LIMIT_RAD_S:g} rad/s，才算稳定送达。"
            "角速度先按每个初态的四个关节和全部送达后时间步计算 RMS，再对有送达后数据的初态取平均。"
        )
    elif task == "dm-finger-spin":
        entry["description"] = "持续拨动转子"
        entry["fields"] = [
            ["at_goal", "达标窗口占比", "%"],
            ["spin_rad_s", "平均有向角速度", "rad/s"],
            ["forward", "方向正确占比", "%"],
            ["above", "转速达标时间占比", "%"],
        ]
        entry["definition"] = (
            f"转轴负方向为目标方向。前 1 秒接近转子，随后每秒检查平均有向角速度 ≥ {SPIN_RAD_S:g} rad/s，"
            "且至少 95% 的时间沿目标方向旋转。"
        )
    elif task == "dm-hopper-hop":
        entry["description"] = "单脚连续前跳"
        speed = hopper.HOP_SPEED_M_S
        entry["fields"] = [
            ["at_goal", f"{speed:g} m/s 达标窗口", "%"],
            ["speed_m_s", "平均前进速度", "m/s"],
            ["landings_per_s", "每秒落地次数", "次"],
            ["posture", "姿态合格占比", "%"],
        ]
        entry["definition"] = (
            f"起身 2 秒后，每 3 秒检查平均速度 ≥ {speed:g} m/s、至少 3 次腾空后落地，"
            "且至少 80% 的时间躯干相对脚高 ≥ 0.55 m、俯仰角绝对值 ≤ 45°。"
            "腾空要求足部原点高度 ≥ 0.06 m 且脚尖、脚跟均无接触，连续至少 60 ms。"
        )
    elif task == "dm-hopper-stand":
        entry["description"] = "单脚站稳"
        entry["fields"] = [
            ["at_goal", "站稳时间占比", "%"],
            ["longest_seconds", "最长连续站稳均值", "秒"],
            ["contact", "足部接触占比", "%"],
            ["abs_speed_m_s", "平均水平速率", "m/s"],
        ]
        entry["definition"] = (
            f"躯干高出脚部至少 {hopper.HEIGHT_M:g} m，俯仰角绝对值 ≤ {hopper.MAX_PITCH_DEG:g}°，"
            f"水平速度绝对值 ≤ {hopper.DRIFT_M_S:g} m/s，且脚尖或脚跟触觉读数大于零。"
        )
    elif task == "dm-cheetah":
        entry["description"] = "高速奔跑"
        entry["fields"] = [
            ["at_goal", "同时达标占比", "%"],
            ["speed_m_s", "平均前进速度", "m/s"],
            ["posture", "姿态合格占比", "%"],
            ["flipped", "翻倒或提前终止", "%"],
        ]
        entry["definition"] = (
            f"起跑 {cheetah.WARMUP_S:g} 秒后，速度 ≥ {cheetah.SPEED_M_S:g} m/s、"
            f"高度 ≥ {cheetah.HEIGHT_M:g} m 且俯仰角绝对值 ≤ {cheetah.MAX_PITCH_DEG:g}° 时计为达标。"
        )
    elif task in TOLERANCES:
        pos_tol, vel_tol = TOLERANCES[task]
        entry["description"] = "回到原点并稳定"
        entry["fields"] = [
            ["at_goal", "稳定成功率", "%"],
            ["settling_s", "平均稳定用时", "秒"],
            ["stable_fraction", "稳定时间占比", "%"],
            ["failure", "提前终止占比", "%"],
        ]
        entry["definition"] = (
            f"最后 1 秒的每一步均须满足位置范数 ≤ {pos_tol:g} m 且速度范数 ≤ {vel_tol:g} m/s。"
            "稳定用时从开始计至最后一次离开容差区的步末，失败按时限计。"
        )
    elif task == "point_mass":
        entry["description"] = "定点停留"
        entry["fields"] = [
            ["at_goal", "成功率", "%"],
            ["within_two", "两秒内完成", "%"],
            ["completion_s", "平均完成时间", "秒"],
            ["closest_m", "平均最近距离", "m"],
        ]
        entry["definition"] = (
            f"蓝色质点中心距红色目标中心小于 {RADIUS_M * 100:g} cm 并连续停留 {POINT_HOLD_SECONDS:g} 秒即成功。"
            "失败按时限计入平均完成时间。"
        )
    elif task == "dm-reacher" or task.startswith("dm-finger-turn-"):
        turning = task.startswith("dm-finger-turn-")
        entry["description"] = "转到目标并保持" if turning else "触达并保持"
        entry["fields"] = [
            ["at_goal", "命中时间占比", "%"],
            ["held", "持续命中初态", "%"],
            ["longest_seconds", "最长连续命中均值", "秒"],
            ["distance_m", "平均平面距离", "m"],
        ]
        entry["definition"] = (
            f"青色标记与红色目标中心的平面距离 ≤ {best['radius_m'] * 100:g} cm 时计为命中。"
            if turning
            else f"末端与蓝色目标中心的平面距离 ≤ {RADIUS_M * 100:g} cm 时计为命中。"
        ) + f"持续命中指在该初态下至少连续命中 {HOLD_SECONDS:g} 秒。"
    elif task == "dm-walker":
        entry["description"] = f"目标速度 {TARGET_SPEED[task]:g} m/s"
        entry["fields"] = [
            ["walking", "步态合格片段", "%"],
            ["alternating", "双脚交替片段", "%"],
            ["at_goal", "高度与速度达标", "%"],
            ["speed_m_s", "平均前进速度", "m/s"],
        ]
        entry["definition"] = (
            "第 5 秒起，每 5 秒检查双脚交替、落脚角度、滑动、抬脚、腾空和前进速度。左腿为蓝色，右腿为棕色。"
        )
    elif task == "dm-stander":
        entry["description"] = "原地站稳"
        entry["fields"] = [
            ["at_goal", "站稳时间占比", "%"],
            ["longest_seconds", "最长连续站稳均值", "秒"],
            ["height_m", "平均躯干高度", "m"],
            ["abs_speed_m_s", "平均水平速率", "m/s"],
        ]
        entry["definition"] = (
            f"躯干高度 ≥ {HEIGHT_M:g} m、俯仰角绝对值 ≤ {MAX_PITCH_DEG:g}°，"
            f"且水平速度绝对值 ≤ {MAX_DRIFT:g} m/s 时计为站稳。"
        )
    else:
        speed = TARGET_SPEED[task]
        entry.update(
            {
                "description": f"目标速度 {speed:g} m/s",
                "definition": f"逐步判定躯干高度 ≥ {HEIGHT_M} m 且前进速度 ≥ {speed:g} m/s。",
                "fields": [
                    ["at_goal", "同时达标占比", "%"],
                    ["longest_seconds", "最长连续达标均值", "秒"],
                    ["height_m", "平均躯干高度", "m"],
                    ["speed_m_s", "平均前进速度", "m/s"],
                ],
            }
        )
    if task in {"dm-quadruped-run", "dm-quadruped-walk", "dm-humanoid-run", "dm-humanoid-walk"}:
        entry["definition"] += "提前结束所在窗口及后续窗口计零。"
    entry["selection"] = selection_text(task, entry["fields"])
    if repeat:
        note += verification_note(report, run, repeat, entry["fields"][0][1])
    entry["note"] = note + comparison
    entry.update(replay(run, best, seed, poster_time))
    data["results"] = [entry, *(old for old in data["results"] if old["id"] != task)]
    write_manifest(manifest, data)
    print(f"{task} {iteration} {quality(best):.4%} {entry['status']}")


def write_manifest(manifest: Path, data: dict) -> None:
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Run directory containing task_config.yaml, events, checkpoints and eval.jsonl"
    )
    parser.add_argument(
        "--repeat", type=Path, help="Second run's eval.jsonl alongside its task_config.yaml and timing.json"
    )
    parser.add_argument("--play-seed", type=int, default=2027)
    parser.add_argument("--poster-time", type=float, default=4)
    parser.add_argument("--comparison", default="", help="Additional measured comparison for this run")
    args = parser.parse_args()
    publish(args.run.resolve(), args.repeat, args.play_seed, args.poster_time, args.comparison)
