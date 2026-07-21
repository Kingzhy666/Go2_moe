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
        init_noise_std=0.5,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        # 使用项目内的 PPO 诊断实现，而不是 rsl_rl 包中默认的 PPO。
        class_name="go2_first.tasks.manager_based.go2_first.agents.ppo:PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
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
    # V2 固定使用 4 个专家。expert_0 到 expert_3 只是网络索引，不对应
    # “前进 / 后退 / 转弯 / 某种地形”等人工指定的职责；训练会根据历史观测
    # 和 PPO 奖励，让它们自行形成互补的表征。要判断实际分工，应结合门控
    # 权重与速度、地形等条件分组统计，不能仅凭编号下结论。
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
