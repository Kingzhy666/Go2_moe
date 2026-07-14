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
    history_obs_group: str = "actor_history"
    current_obs_group: str = "actor_current"


@configclass
class MoEFlatPPORunnerCfg(PPORunnerCfg):
    """V2 平地 MoE 的训练参数。"""

    experiment_name = "go2_moe_flat_v2"
    # 左边的 policy/critic 是 PPO 的逻辑角色名；右边才是环境实际输出的观测组名。
    # policy 并非一个环境 group，而是 actor_history 与 actor_current 的组合。
    obs_groups = {
        "policy": ["actor_history", "actor_current"],
        "critic": ["critic"],
    }
    policy = MoEActorCriticCfg(
        init_noise_std=1.0,
        # 是否进行归一化
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        # Actor 真正收到的是 32 维 latent + 48 维当前观测 = 80 维。
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
