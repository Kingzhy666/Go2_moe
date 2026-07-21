# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""AER reward aggregation and runtime environment for Go2-MOE-v2."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
from isaaclab.managers import CommandManager, CurriculumManager, RewardManager, TerminationManager


class AERRewardManager(RewardManager):
    """Combine task rewards and auxiliary penalties with the AER formulation."""

    # These names must exactly match the positive terms in the AER reward config.
    positive_terms = {"track_lin_vel_xy", "track_ang_vel_z", "energy_new_actual"}
    sigma_aux = 0.02

    def compute(self, dt: float) -> torch.Tensor:
        """Compute ``positive_reward * exp(negative_reward / sigma_aux)``."""
        self._reward_buf.zero_()
        positive_reward = torch.zeros_like(self._reward_buf)
        negative_reward = torch.zeros_like(self._reward_buf)

        for term_idx, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
            if term_cfg.weight == 0.0:
                self._step_reward[:, term_idx] = 0.0
                continue

            value = term_cfg.func(self._env, **term_cfg.params) * term_cfg.weight * dt
            self._episode_sums[name] += value
            self._step_reward[:, term_idx] = value / dt

            if name in self.positive_terms:
                positive_reward += value
            else:
                negative_reward += value

        self._reward_buf[:] = positive_reward * torch.exp(negative_reward / self.sigma_aux)
        return self._reward_buf


class MoEAeRManagerBasedRLEnv(ManagerBasedRLEnv):
    """Manager-based terrain environment using the AER reward manager."""

    def load_managers(self):
        self.command_manager = CommandManager(self.cfg.commands, self)
        print("[INFO] Command Manager: ", self.command_manager)

        # Skip ManagerBasedRLEnv.load_managers(), which would create the standard
        # RewardManager, and load only the lower-level managers here.
        ManagerBasedEnv.load_managers(self)

        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        print("[INFO] Termination Manager: ", self.termination_manager)

        self.reward_manager = AERRewardManager(self.cfg.rewards, self)
        print("[INFO] AER Reward Manager: ", self.reward_manager)

        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        print("[INFO] Curriculum Manager: ", self.curriculum_manager)

        self._configure_gym_env_spaces()

        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
