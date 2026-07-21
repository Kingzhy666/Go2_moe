# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="Template-Go2-First-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_first_env_cfg:Go2FirstEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)


gym.register(
    id="Go2-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:GO2FlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    # MOE + flat
    id="Go2-MOE-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # 这个任务 ID 会使用 V2 的 MoE 环境和 MoE PPO 配置，而不是普通 Go2-Flat-v0 配置。
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:Go2MoEFlatV2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MoEFlatPPORunnerCfg",
    },
)


gym.register(
    # 加入height_scan
    id="Go2-MOE-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # v0 保留为已验证的平地 V2；v1 才使用 height scan 与混合地形。
        "env_cfg_entry_point": f"{__name__}.terrains_env_cfg:Go2MoETerrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MoETerrainPPORunnerCfg",
    },
)

gym.register(
    # 加入 AER 奖励聚合框架，其余配置与 Go2-MOE-v1 保持一致。
    id="Go2-MOE-v2",
    entry_point=f"{__name__}.aer_env:MoEAeRManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # AER 运行时在 aer_env.py，地形与奖励配置在 terrains_aer_env_cfg.py。
        "env_cfg_entry_point": f"{__name__}.terrains_aer_env_cfg:Go2MoETerrainAEREnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MoETerrainPPORunnerCfg",
    },
)

gym.register(
    # 加入 AER 奖励聚合框架，其余配置与 Go2-MOE-v1 保持一致。
    id="Go2-MOE-Parkour-v0",
    entry_point=f"{__name__}.aer_env:MoEAeRManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # AER 运行时在 aer_env.py，地形与奖励配置在 terrains_aer_env_cfg.py。
        "env_cfg_entry_point": f"{__name__}.terrains_aer_env_cfg:Go2MoETerrainAEREnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:MoETerrainPPORunnerCfg",
    },
)
