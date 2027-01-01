"""Time a complete mxlab training command, including startup and shutdown."""

import argparse
import json
import platform
import re
import subprocess
import time
from pathlib import Path


def training_hardware(run: Path) -> dict[str, str]:
    """Record processor models on the training machine, after the timed interval."""
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo.read_text(), re.MULTILINE)
        if match:
            cpu = re.sub(r" \d+-Core Processor$", "", match[1].strip())
    hardware = {"cpu": cpu} if cpu else {}

    # Use the devices APPO actually selected, respecting CUDA_VISIBLE_DEVICES.
    log = run / "logs/learner.log"
    if log.is_file():
        with log.open() as lines:
            execution = next((line for line in lines if "APPO execution " in line), "")
        devices = re.findall(r"(?:learner|collector)=(cuda:\d+)", execution)
        if devices:
            import torch

            hardware["gpu"] = " + ".join(torch.cuda.get_device_name(d) for d in dict.fromkeys(devices))
    return hardware


def save_timing(run: Path, start: float, elapsed: float) -> None:
    # Freeze the original checkpoint write times before moving the run.
    checkpoints = {
        path.stem.removeprefix("checkpoint_"): path.stat().st_mtime - start
        for path in sorted((run / "checkpoints").glob("checkpoint_*.pt"))
    }
    if not all(0 <= seconds <= elapsed for seconds in checkpoints.values()):
        raise ValueError("Checkpoint timestamps are outside the training process lifetime")
    timing = {"start": start, "elapsed": elapsed, "checkpoints": checkpoints, "hardware": training_hardware(run)}
    (run / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Environment name, e.g. dm-runner")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides for mxlab train")
    args = parser.parse_args()
    root = Path("runs") / args.task / "motrix/torch/appo"
    existing = set(root.glob("*/task_config.yaml"))
    start = time.time()
    clock = time.monotonic()
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    subprocess.run(
        ["mxlab", "train", "--config-dir", str(config_dir), f"task={args.task}/motrix.appo", *args.overrides],
        check=True,
    )
    elapsed = time.monotonic() - clock
    configs = set(root.glob("*/task_config.yaml")) - existing
    if len(configs) != 1:
        raise RuntimeError(f"Cannot identify a single new run under {root}")
    run = configs.pop().parent
    save_timing(run, start, elapsed)
    print(f"{run}  {elapsed:.2f} s")
