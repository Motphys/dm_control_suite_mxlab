# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared lighting for the control suite. Task models own their ground and contacts."""

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import LightCfg, SceneAssetsCfg, SceneCfg, SceneObjsCfg, SceneVisualCfg, SkyboxCfg


@configclass
class ControlSuiteAssetsCfg(SceneAssetsCfg):
    skybox: SkyboxCfg = SkyboxCfg(color_top=(0.4, 0.4, 0.4), color_bottom=(0.0, 0.0, 0.0))


@configclass
class ControlSuiteObjsCfg(SceneObjsCfg):
    sun: LightCfg = LightCfg(
        direction=(0.0, 1.0, -1.0),
        color=(0.7, 0.7, 0.7),
        illuminance=10_000.0,
        cast_shadows=True,
    )


@configclass
class ControlSuiteSceneCfg(SceneCfg):
    """Use the neutral Hopper lighting with a world-fixed sun across tasks."""

    assets: ControlSuiteAssetsCfg = ControlSuiteAssetsCfg()
    objs: ControlSuiteObjsCfg = ControlSuiteObjsCfg()
    visual: SceneVisualCfg = SceneVisualCfg(
        ambient_light_color=(0.1, 0.1, 0.1),
        ambient_light_brightness=1_000.0,
        head_light_color=(0.4, 0.4, 0.4),
        head_light_luminous_power=1_000.0,
        tone_mapping="none",
    )
