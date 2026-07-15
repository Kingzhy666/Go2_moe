# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 200
    experiment_name = "go2_flat"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class MoEActorCriticCfg(RslRlPpoActorCriticCfg):
    """告诉 PPO：本任务不用默认 ActorCritic，而是用我们写的 MoE 网络。"""

    # RSL-RL 会按“模块路径:类名”导入这个自定义网络。
    class_name: str = "go2_first.tasks.manager_based.go2_first.agents.actor_critic_moe:ActorCriticMoE"
    # V2 先固定为 4 个专家；平地实验的目的只是确认 MoE 不破坏基础步态。
    num_experts: int = 4
    # 四个专家最终都输出同样大小的 32 维“历史摘要”。
    latent_dim: int = 32
    moe_hidden_dims: list[int] = [256, 128]
    # ``policy`` 是 10 帧历史；``single_obs`` 是当前 1 帧可部署观测。
    history_obs_group: str = "policy"
    current_obs_group: str = "single_obs"


@configclass
class MoEFlatPPORunnerCfg(PPORunnerCfg):
    """V2 平地 MoE 的训练参数。"""

    experiment_name = "go2_moe_flat_v2"
    # 左边是 PPO 的逻辑角色名，右边是环境实际输出的观测组名。
    # Actor 同时接收 10 帧 ``policy`` 和当前帧 ``single_obs``。
    obs_groups = {
        "policy": ["policy", "single_obs"],
        "critic": ["critic"],
    }
    policy = MoEActorCriticCfg(
        init_noise_std=1.0,
        # 是否进行归一化
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        # V0、V1 的 Actor 都是：32 维 latent + 45 维当前观测 = 77 维。
        # V1 的 height_scan 仅属于 Critic，不会改变 Actor 网络输入大小。
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )


@configclass
class MoETerrainPPORunnerCfg(MoEFlatPPORunnerCfg):
    """多地形 + height scan 的 MoE 训练配置；这是全新训练，不恢复 V2 checkpoint。"""

    experiment_name = "go2_moe_terrain_v0"
