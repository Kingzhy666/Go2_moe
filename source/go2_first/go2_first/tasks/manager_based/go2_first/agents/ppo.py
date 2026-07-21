# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain
from tensordict import TensorDict

from rsl_rl.modules import ActorCritic, ActorCriticCNN, ActorCriticRecurrent
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable


def _check_finite(name: str, value: torch.Tensor, context: str = "") -> None:
    """Raise immediately when a tensor contains NaN or Inf.

    This is intentionally a check only: it never replaces or clamps values.  The
    first failing check is therefore the earliest point at which the PPO update
    becomes invalid.
    """
    if not (value.is_floating_point() or value.is_complex()):
        return
    finite = torch.isfinite(value)
    if bool(finite.all()):
        return

    bad = (~finite).nonzero(as_tuple=False)
    finite_values = value.detach()[finite]
    if finite_values.numel():
        min_value = finite_values.min().item()
        max_value = finite_values.max().item()
    else:
        min_value = "none"
        max_value = "none"
    raise RuntimeError(
        f"{name} contains NaN/Inf{f' ({context})' if context else ''}; "
        f"shape={tuple(value.shape)}, first_bad_index={bad[0].tolist()}, "
        f"finite_min={min_value}, finite_max={max_value}"
    )


def _check_module_parameters_finite(module: nn.Module, context: str) -> None:
    """Check model parameters, identifying the exact parameter that failed."""
    for name, parameter in module.named_parameters():
        _check_finite(f"parameter {name}", parameter.data, context)


def _check_module_gradients_finite(module: nn.Module, context: str) -> None:
    """Check every available parameter gradient after backward/reduction/clipping."""
    for name, parameter in module.named_parameters():
        if parameter.grad is not None:
            _check_finite(f"gradient {name}", parameter.grad, context)


def _check_optimizer_state_finite(
    optimizer: optim.Optimizer, context: str, parameter_names: dict[int, str] | None = None
) -> None:
    """Check Adam/RMSProp state tensors after an optimizer update."""
    for parameter, state in optimizer.state.items():
        parameter_name = (parameter_names or {}).get(id(parameter), f"parameter_id={id(parameter)}")
        for state_name, value in state.items():
            if isinstance(value, torch.Tensor):
                _check_finite(f"optimizer state {parameter_name}.{state_name}", value, context)


class PPO:
    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    policy: ActorCritic | ActorCriticRecurrent | ActorCriticCNN
    """The actor critic module."""

    def __init__(
        self,
        policy: ActorCritic | ActorCriticRecurrent | ActorCriticCNN,
        storage: RolloutStorage,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        # Device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None

        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg:
            # Extract parameters used in ppo
            rnd_lr = rnd_cfg.pop("learning_rate", 1e-3)
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_lr)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # Resolve the data augmentation function (supports string names or direct callables)
            symmetry_cfg["data_augmentation_func"] = resolve_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    f"Symmetry configuration exists but the function is not callable: "
                    f"{symmetry_cfg['data_augmentation_func']}"
                )
            # Check if the policy is compatible with symmetry
            if isinstance(policy, ActorCriticRecurrent):
                raise ValueError("Symmetry augmentation is not supported for recurrent policies.")
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.policy = policy
        self.policy.to(self.device)

        # Create the optimizer
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        # Add storage
        self.storage = storage
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        # Compute the actions and values
        self.transition.actions = self.policy.act(obs).detach()
        _check_finite("rollout actions", self.transition.actions, "rollout")
        self.transition.values = self.policy.evaluate(obs).detach()
        _check_finite("rollout values", self.transition.values, "rollout")
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        _check_finite("rollout actions_log_prob", self.transition.actions_log_prob, "rollout")
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        _check_finite("rollout action_mean", self.transition.action_mean, "rollout")
        _check_finite("rollout action_std", self.transition.action_sigma, "rollout")
        # Record observations before env.step()
        self.transition.observations = obs
        return self.transition.actions

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        # Update the normalizers
        self.policy.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        # Note: We clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        _check_finite("environment rewards", rewards, "rollout")

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # Record the transition
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs: TensorDict) -> None:
        st = self.storage
        # Compute value for the last step
        last_values = self.policy.evaluate(obs).detach()
        _check_finite("last_values", last_values, "compute_returns")
        _check_finite("storage rewards", st.rewards, "compute_returns")
        _check_finite("storage values", st.values, "compute_returns")
        # Compute returns and advantages
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            # If we are at the last step, bootstrap the return value
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            # 1 if we are not in a terminal state, 0 otherwise
            next_is_not_terminal = 1.0 - st.dones[step].float()
            # TD error: r_t + gamma * V(s_{t+1}) - V(s_t)
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            _check_finite("delta", delta, f"compute_returns step={step}")
            # Advantage: A(s_t, a_t) = delta_t + gamma * lambda * A(s_{t+1}, a_{t+1})
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            # Return: R_t = A(s_t, a_t) + V(s_t)
            st.returns[step] = advantage + st.values[step]
            _check_finite("return", st.returns[step], f"compute_returns step={step}")
        # Compute the advantages
        st.advantages = st.returns - st.values
        _check_finite("advantages before normalization", st.advantages, "compute_returns")
        # Normalize the advantages if per minibatch normalization is not used
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)
        _check_finite("advantages after normalization", st.advantages, "compute_returns")

    @torch.no_grad()
    def _compute_moe_gate_metrics(self, max_samples: int = 8192) -> dict[str, float]:
        """Measure how the soft MoE gate uses its experts on the latest rollout.

        ``weight`` 是一个专家在所有抽样状态上的平均 softmax 权重，表示它平均
        贡献了多少；``top1`` 是该专家权重最大时所占的状态比例。二者都只描述
        使用频率，不代表人工定义的专家职责。若要解释“各专家在做什么”，应将
        权重再按速度指令、地形类型或机器人状态分组。抽样使得即使 rollout 有
        数十万条观测，这个诊断也不会明显增加训练开销。
        """
        get_gate_weights = getattr(self.policy, "get_gate_weights", None)
        if not callable(get_gate_weights):
            return {}

        observations = self.storage.observations.flatten(0, 1)
        num_observations = observations.batch_size[0]
        if num_observations == 0:
            return {}

        sample_size = min(max_samples, num_observations)
        if sample_size < num_observations:
            sample_indices = torch.linspace(
                0,
                num_observations - 1,
                steps=sample_size,
                device=self.device,
            ).long()
            observations = observations[sample_indices]

        gate_weights = get_gate_weights(observations)
        _check_finite("MoE gate weights", gate_weights, "gate metrics")

        num_experts = gate_weights.shape[-1]
        mean_weights = gate_weights.mean(dim=0)
        top1_usage = torch.bincount(gate_weights.argmax(dim=-1), minlength=num_experts).float()
        top1_usage /= gate_weights.shape[0]

        # 归一化后 0 表示几乎只信一个专家，1 表示每个状态都平均混合所有专家。
        gate_entropy = -(gate_weights * gate_weights.clamp_min(1.0e-8).log()).sum(dim=-1).mean()
        normalized_entropy = gate_entropy / torch.log(gate_weights.new_tensor(float(num_experts)))
        gate_confidence = gate_weights.max(dim=-1).values.mean()

        metric_values = torch.cat(
            (
                mean_weights,
                top1_usage,
                normalized_entropy.unsqueeze(0),
                gate_confidence.unsqueeze(0),
            )
        )
        if self.is_multi_gpu:
            torch.distributed.all_reduce(metric_values, op=torch.distributed.ReduceOp.SUM)
            metric_values /= self.gpu_world_size

        metrics = {}
        for expert_index in range(num_experts):
            metrics[f"moe/expert_{expert_index}_weight"] = metric_values[expert_index].item()
            metrics[f"moe/expert_{expert_index}_top1"] = metric_values[num_experts + expert_index].item()
        metrics["moe/gate_entropy"] = metric_values[-2].item()
        metrics["moe/gate_confidence"] = metric_values[-1].item()
        return metrics

    def update(self) -> dict[str, float]:
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini batch generator
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for update_index, batch in enumerate(generator):
            (
                obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                hidden_states_batch,
                masks_batch,
            ) = batch
            context = f"update minibatch={update_index + 1}/{self.num_learning_epochs * self.num_mini_batches}"
            _check_module_parameters_finite(self.policy, f"before {context}")
            _check_finite("actions_batch", actions_batch, context)
            _check_finite("target_values_batch", target_values_batch, context)
            _check_finite("advantages_batch", advantages_batch, context)
            _check_finite("returns_batch", returns_batch, context)
            _check_finite("old_actions_log_prob_batch", old_actions_log_prob_batch, context)
            _check_finite("old_mu_batch", old_mu_batch, context)
            _check_finite("old_sigma_batch", old_sigma_batch, context)

            num_aug = 1  # Number of augmentations per sample. Starts at 1 for no augmentation.
            original_batch_size = obs_batch.batch_size[0]

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)
                _check_finite("normalized advantages_batch", advantages_batch, context)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch,
                    actions=actions_batch,
                    env=self.symmetry["_env"],
                )
                # Compute number of augmentations per sample
                num_aug = int(obs_batch.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            self.policy.act(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            _check_finite("actions_log_prob_batch", actions_log_prob_batch, context)
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[1])
            _check_finite("value_batch", value_batch, context)
            # Note: We only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]
            _check_finite("mu_batch", mu_batch, context)
            _check_finite("sigma_batch", sigma_batch, context)
            _check_finite("entropy_batch", entropy_batch, context)

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)
                    _check_finite("kl", kl, context)
                    _check_finite("kl_mean", kl_mean, context)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            _check_finite("ratio", ratio, context)
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            _check_finite("surrogate", surrogate, context)
            _check_finite("surrogate_clipped", surrogate_clipped, context)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            _check_finite("surrogate_loss", surrogate_loss, context)

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                _check_finite("value_losses", value_losses, context)
                _check_finite("value_losses_clipped", value_losses_clipped, context)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()
            _check_finite("value_loss", value_loss, context)

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()
            _check_finite("loss before auxiliary losses", loss, context)

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(obs=obs_batch, actions=None, env=self.symmetry["_env"])
                    # Compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the action_batch from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()
                _check_finite("symmetry_loss", symmetry_loss, context)

            # RND loss
            # TODO: Move this processing to inside RND module.
            if self.rnd:
                # Extract the rnd_state
                # TODO: Check if we still need torch no grad. It is just an affine transformation.
                with torch.no_grad():
                    rnd_state_batch = self.rnd.get_rnd_state(obs_batch[:original_batch_size])
                    rnd_state_batch = self.rnd.state_normalizer(rnd_state_batch)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)
                _check_finite("rnd_loss", rnd_loss, context)

            _check_finite("final loss", loss, context)

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            _check_module_gradients_finite(self.policy, f"after backward {context}")
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()
                _check_module_gradients_finite(self.rnd.predictor, f"after RND backward {context}")

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()
                _check_module_gradients_finite(self.policy, f"after distributed reduction {context}")

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            _check_module_gradients_finite(self.policy, f"after gradient clipping {context}")
            _check_optimizer_state_finite(
                self.optimizer,
                f"before optimizer.step {context}",
                {id(parameter): name for name, parameter in self.policy.named_parameters()},
            )
            self.optimizer.step()
            _check_module_parameters_finite(self.policy, f"after optimizer.step {context}")
            _check_optimizer_state_finite(
                self.optimizer,
                f"after optimizer.step {context}",
                {id(parameter): name for name, parameter in self.policy.named_parameters()},
            )
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()
                _check_module_parameters_finite(self.rnd.predictor, f"after RND optimizer.step {context}")
                _check_optimizer_state_finite(
                    self.rnd_optimizer,
                    f"after RND optimizer.step {context}",
                    {id(parameter): name for name, parameter in self.rnd.predictor.named_parameters()},
                )

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # 在清空 rollout 前，用更新后的门控网络统计四个专家的使用情况。
        moe_gate_metrics = self._compute_moe_gate_metrics()

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss
        loss_dict.update(moe_gate_metrics)

        return loss_dict

    def broadcast_parameters(self) -> None:
        """Broadcast model parameters to all GPUs."""
        # Obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # Broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # Load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[1])

    def reduce_parameters(self) -> None:
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # Get all parameters
        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # Copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # Update the offset for the next parameter
                offset += numel
