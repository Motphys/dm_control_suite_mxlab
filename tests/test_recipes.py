"""Check the project recipes against the installed Hydra schemas and task registry."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_module
from motrix_env_core import registry
from motrix_rl.cli import to_typed_config
from motrix_rl.config import TrainConfig
from motrix_rl.plugins import load_plugins
from motrix_rl_appo.config import AppoCfg

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RECIPES = sorted(path.relative_to(CONFIGS / "task").with_suffix("") for path in CONFIGS.glob("task/*/*.yaml"))


@pytest.mark.integration
@pytest.mark.parametrize("recipe", RECIPES, ids=str)
def test_recipe_resolves_environment_and_provider(recipe: Path) -> None:
    load_plugins()
    with initialize_config_module(version_base=None, config_module="motrix_rl.configs"):
        cfg = compose("train", overrides=[f"hydra.searchpath=[{CONFIGS.as_uri()}]", f"task={recipe.as_posix()}"])
    train = to_typed_config(cfg, TrainConfig)
    assert train.task.env == recipe.parent.name
    assert registry.contains(train.task.env)
    assert isinstance(train.algo, AppoCfg)
    assert f"{train.task.rllib}.{train.task.algo}" == recipe.name
