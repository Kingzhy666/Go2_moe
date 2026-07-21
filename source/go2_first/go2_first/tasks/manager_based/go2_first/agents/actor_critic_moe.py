"""PPO 的 MoE Actor + 普通 Critic。

可以把这个文件理解为策略网络本体：

    最近 10 帧可部署本体感觉 (450 维) -> 4 个专家 + 门控 -> 32 维摘要
    32 维摘要 + 当前身体感觉 (45 维) -> Actor MLP -> 12 个关节动作

Actor 从不读取 ``critic`` 观测；Critic 则是独立的普通 MLP，可以读取仿真
中的特权信息来帮助 PPO 学习打分。这不意味着部署时需要特权信息：部署只用 Actor。
"""

from __future__ import annotations

from typing import Any, NoReturn

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.networks import EmpiricalNormalization, MLP


def _check_finite(name: str, x: torch.Tensor) -> None:
    """Raise immediately when a tensor contains NaN or Inf values."""
    finite = torch.isfinite(x)
    if bool(finite.all()):
        return

    x_detached = x.detach()
    safe_x = torch.nan_to_num(x_detached)
    if x_detached.ndim >= 2:
        bad_envs = (~finite).any(dim=-1).nonzero(as_tuple=False).flatten()
        location = f"env ids: {bad_envs[:20].tolist()}, "
    else:
        location = "non-batched tensor, "
    raise RuntimeError(
        f"{name} contains NaN/Inf; {location}"
        f"min={safe_x.min().item()}, max={safe_x.max().item()}"
    )


class MoEEncoder(nn.Module):
    """软 MoE 编码器：每个专家都计算一次，再按门控权重混合。

    ``experts[0]`` 到 ``experts[3]`` 没有预设语义或人工规则：它们的网络
    结构完全相同，只是参数各自独立。门控网络和 PPO 的梯度会让它们按训练
    数据自行分工；某个专家可能倾向于某类步态/速度/地形，也可能只是在不同
    历史运动状态下提供互补特征。因而不能把专家编号直接解释为固定功能。
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        num_experts: int,
        hidden_dims: list[int] | tuple[int, ...],
        activation: str,
    ) -> None:
        super().__init__()
        # 门控网络只输出“该多相信每个专家多少”的分数，长度等于专家数。
        # 这不是硬编码的任务分派器；它同样由训练数据学习。
        self.gate = MLP(input_dim, num_experts, hidden_dims, activation)
        # 四个专家结构相同、参数不同；每个专家都把 450 维历史压缩到 32 维。
        # 索引仅用于诊断：0、1、2、3 没有固定的行为含义。
        self.experts = nn.ModuleList(
            [MLP(input_dim, latent_dim, hidden_dims, activation) for _ in range(num_experts)]
        )

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # softmax 后每行权重之和为 1。例如 [0.7, 0.1, 0.1, 0.1] 代表主要采用
        # experts[0]；注意 Python 索引从 0 开始，日志中的 expert_0 即这里的第一个专家。
        weights = torch.softmax(self.gate(history), dim=-1)
        # 输出形状为 [批量大小, 4 个专家, 32 维 latent]。
        expert_latents = torch.stack([expert(history) for expert in self.experts], dim=1)
        # 加权平均得到最终的 32 维历史摘要，而不是硬选某一个专家。
        latent = torch.sum(weights.unsqueeze(-1) * expert_latents, dim=1)
        return latent, weights


class ActorCriticMoE(nn.Module):
    """供 RSL-RL/PPO 调用的完整策略：MoE Actor + 普通 Critic。"""

    is_recurrent = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: list[int] | tuple[int, ...] = (256, 128),
        critic_hidden_dims: list[int] | tuple[int, ...] = (512, 256, 128),
        moe_hidden_dims: list[int] | tuple[int, ...] = (256, 128),
        num_experts: int = 4,
        latent_dim: int = 32,
        history_obs_group: str = "policy",
        current_obs_group: str = "single_obs",
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        state_dependent_std: bool = False,
        **kwargs: dict[str, Any],
    ) -> None:
        super().__init__()
        if kwargs:
            print("ActorCriticMoE.__init__ ignoring unexpected arguments: " + str(list(kwargs)))
        if history_obs_group not in obs or current_obs_group not in obs:
            raise KeyError(
                f"MoE actor requires '{history_obs_group}' and '{current_obs_group}' observation groups; "
                f"received {list(obs.keys())}."
            )
        if "critic" not in obs_groups:
            raise KeyError("MoE actor-critic requires a critic observation set.")
        if noise_std_type != "scalar" or state_dependent_std:
            raise ValueError("ActorCriticMoE V2 supports scalar, state-independent action noise only.")

        # 保存环境观测组的名字：policy 为历史，single_obs 为当前帧。
        self.history_obs_group = history_obs_group
        self.current_obs_group = current_obs_group
        self.critic_obs_groups = obs_groups["critic"]
        history_dim = obs[history_obs_group].shape[-1]
        current_dim = obs[current_obs_group].shape[-1]
        critic_dim = sum(obs[group].shape[-1] for group in self.critic_obs_groups)

        # 不同观测的量纲差别很大（速度、角度、力），先归一化会让网络更容易训练。
        self.actor_obs_normalization = actor_obs_normalization
        self.actor_obs_normalizer = (
            EmpiricalNormalization(history_dim + current_dim) if actor_obs_normalization else nn.Identity()
        )
        self.critic_obs_normalization = critic_obs_normalization
        self.critic_obs_normalizer = EmpiricalNormalization(critic_dim) if critic_obs_normalization else nn.Identity()

        # Actor 路径：450 维历史 -> MoE -> 32 维，再和当前 45 维拼起来。
        self.moe_encoder = MoEEncoder(history_dim, latent_dim, num_experts, moe_hidden_dims, activation)
        self.actor = MLP(latent_dim + current_dim, num_actions, actor_hidden_dims, activation)
        # Critic 路径完全不走 MoE：维度由实际特权观测自动确定，直接预测标量 V(s)。
        self.critic = MLP(critic_dim, 1, critic_hidden_dims, activation)
        # PPO 在训练时会围绕 Actor 均值采样动作；std 是这份探索噪声的大小。
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution: Normal | None = None
        self.num_experts = num_experts

        print(f"MoE encoder: {num_experts} experts, history={history_dim}, latent={latent_dim}")
        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")
        Normal.set_default_validate_args(False)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass

    def forward(self) -> NoReturn:
        raise NotImplementedError

    @property
    def action_mean(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.entropy().sum(dim=-1)

    def _actor_inputs(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        # 从环境返回的 policy / critic / single_obs 中，只取 Actor 被允许使用的两个。
        history = obs[self.history_obs_group]
        current = obs[self.current_obs_group]
        normalized = self.actor_obs_normalizer(torch.cat((history, current), dim=-1))
        return normalized[..., : history.shape[-1]], normalized[..., history.shape[-1] :]

    def _actor_mean(self, obs: TensorDict) -> torch.Tensor:
        history, current = self._actor_inputs(obs)
        _check_finite("actor normalized history", history)
        _check_finite("actor normalized current observation", current)
        # latent 是“最近 10 帧发生了什么”的浓缩描述。
        latent, _ = self.moe_encoder(history)
        _check_finite("actor MoE latent", latent)
        # 当前帧负责即时反应，历史 latent 提供步态相位和近期运动趋势。
        mean = self.actor(torch.cat((latent, current), dim=-1))
        _check_finite("actor action mean", mean)
        return mean

    # def _update_distribution(self, obs: TensorDict) -> None:
    #     mean = self._actor_mean(obs)
    #     self.distribution = Normal(mean, self.std.expand_as(mean))

    def _update_distribution(self, obs: TensorDict) -> None:
        mean = self._actor_mean(obs)
        _check_finite("action std before clamp", self.std)

        # 防止 PPO 更新后动作噪声标准差变成负数或 NaN
        with torch.no_grad():
            self.std.nan_to_num_(
                nan=0.2,
                posinf=1.0,
                neginf=1.0e-4,
            )
            self.std.clamp_(min=1.0e-4, max=2.0)
        _check_finite("action std after clamp", self.std)

        self.distribution = Normal(
            mean,
            self.std.expand_as(mean),
    )

    def act(self, obs: TensorDict, **kwargs: dict[str, Any]) -> torch.Tensor:
        # 训练阶段：从高斯分布采样，保留一点随机探索。
        self._update_distribution(obs)
        assert self.distribution is not None
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        # 测试/部署阶段：不采样，直接使用最稳定的均值动作。
        return self._actor_mean(obs)

    def evaluate(self, obs: TensorDict, **kwargs: dict[str, Any]) -> torch.Tensor:
        # Critic 只做“这个状态有多好”的打分，不产生关节动作。
        critic_obs = torch.cat([obs[group] for group in self.critic_obs_groups], dim=-1)
        _check_finite("critic raw observation", critic_obs)
        normalized_critic_obs = self.critic_obs_normalizer(critic_obs)
        _check_finite("critic normalized observation", normalized_critic_obs)
        value = self.critic(normalized_critic_obs)
        _check_finite("critic value", value)
        return value

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        # 收集新数据后更新均值/方差统计；这是归一化器的正常学习过程。
        actor_obs = torch.cat((obs[self.history_obs_group], obs[self.current_obs_group]), dim=-1)
        critic_obs = torch.cat([obs[group] for group in self.critic_obs_groups], dim=-1)

        _check_finite("actor raw observation", actor_obs)
        _check_finite("critic raw observation", critic_obs)

        if self.actor_obs_normalization:
            self.actor_obs_normalizer.update(actor_obs)
            _check_finite("actor normalizer mean", self.actor_obs_normalizer.mean)
            _check_finite("actor normalizer std", self.actor_obs_normalizer.std)
        if self.critic_obs_normalization:
            self.critic_obs_normalizer.update(critic_obs)
            _check_finite("critic normalizer mean", self.critic_obs_normalizer.mean)
            _check_finite("critic normalizer std", self.critic_obs_normalizer.std)

    @torch.no_grad()
    def get_gate_weights(self, obs: TensorDict) -> torch.Tensor:
        """返回每个样本对 expert_0..expert_N 的 softmax 门控概率，供诊断使用。

        该值可用来回答“当前状态主要在用哪个专家”，但单次全局平均无法证明
        该专家的具体职责；需要再按速度指令、地形类型或接触状态进行条件统计。
        """
        history, _ = self._actor_inputs(obs)
        return torch.softmax(self.moe_encoder.gate(history), dim=-1)
