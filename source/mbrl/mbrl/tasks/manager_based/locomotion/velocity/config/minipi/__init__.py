# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Template-Isaac-Velocity-Flat-MiniPi-Init-v0",
    entry_point="mbrl.tasks.manager_based.locomotion.velocity.config.minipi.envs.minipi_manager_based_mbrl_env:MiniPiManagerBasedMBRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:MiniPiFlatEnvCfg_INIT",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MiniPiFlatPPORunnerCfg",
    },
)

gym.register(
    id="Template-Isaac-Velocity-Flat-MiniPi-Pretrain-v0",
    entry_point="mbrl.tasks.manager_based.locomotion.velocity.config.minipi.envs.minipi_manager_based_mbrl_env:MiniPiManagerBasedMBRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:MiniPiFlatEnvCfg_PRETRAIN",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MiniPiFlatPPOPretrainRunnerCfg",
    },
)

gym.register(
    id="Template-Isaac-Velocity-Flat-MiniPi-Finetune-v0",
    entry_point="mbrl.tasks.manager_based.locomotion.velocity.config.minipi.envs.minipi_manager_based_mbrl_env:MiniPiManagerBasedMBRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:MiniPiFlatEnvCfg_FINETUNE",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MiniPiFlatPPOFinetuneRunnerCfg",
    },
)

gym.register(
    id="Template-Isaac-Velocity-Flat-MiniPi-Visualize-v0",
    entry_point="mbrl.tasks.manager_based.locomotion.velocity.config.minipi.envs.minipi_manager_based_visualize_env:MiniPiManagerBasedVisualizeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:MiniPiFlatEnvCfg_VISUALIZE",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MiniPiFlatPPOVisualizeRunnerCfg",
    },
)
