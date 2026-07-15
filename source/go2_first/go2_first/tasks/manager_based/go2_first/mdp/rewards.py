# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi
from isaaclab.sensors import ContactSensor, RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)

# 足端滑动惩罚
def feet_slip(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize foot horizontal velocity while the foot is in contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    feet_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(contacts * torch.sum(torch.square(feet_vel_xy), dim=-1), dim=1)


def foot_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return per-foot net contact forces for privileged critic observations only."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return forces.reshape(env.num_envs, -1)


def joint_power(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Return total absolute joint power for a small energy/smoothness penalty.

    Power is ``|joint_velocity * applied_torque|``.  It discourages violent leg swings,
    but it does not prescribe a specific gait such as trot.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_power = torch.abs(
        asset.data.joint_vel[:, asset_cfg.joint_ids] * asset.data.applied_torque[:, asset_cfg.joint_ids]
    )
    return torch.sum(joint_power, dim=1)


class ActionSmoothnessL2(ManagerTermBase):
    """Penalize sudden changes in the *trend* of the policy action.

    Isaac Lab's action manager stores only ``action`` and ``prev_action``.  This term
    safely stores one additional action frame and therefore implements the second
    difference ``a_t - 2 a_(t-1) + a_(t-2)``.  The first two control steps after a
    reset are ignored because there is not enough valid history yet.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        action_dim = env.action_manager.total_action_dim
        self._prev_prev_action = torch.zeros(env.num_envs, action_dim, device=env.device)
        self._history_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        action = env.action_manager.action
        prev_action = env.action_manager.prev_action
        second_difference = torch.square(action - 2.0 * prev_action + self._prev_prev_action)

        # Only calculate this after two valid action transitions in the current episode.
        penalty = torch.sum(second_difference, dim=1) * (self._history_steps >= 2)
        self._prev_prev_action.copy_(prev_action)
        self._history_steps += 1
        return penalty

    def reset(self, env_ids) -> None:
        self._prev_prev_action[env_ids] = 0.0
        self._history_steps[env_ids] = 0


# 摆动脚靠近地面时，不允许快速向前扫；鼓励“先抬脚、再摆腿、再落脚”，减少拖脚和踢台阶。
def feet_regulation(
    env: ManagerBasedRLEnv,
    base_height_target: float,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Penalize fast horizontal swing while a foot is close to the terrain.

    This is a soft trajectory-shaping penalty: a foot near the ground should not sweep
    forward rapidly, while a raised swing foot is almost unpenalized.  It reduces toe
    scuffing and makes the lift--swing--land motion more natural.  ``sensor_cfg`` is
    only used during training to estimate the terrain height; it is never an Actor
    observation.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    feet_xy_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    base_z = asset.data.root_pos_w[:, 2]

    if sensor_cfg is None:
        # This branch is for the flat plane, whose ground height is world z = 0.
        ground_z = torch.zeros_like(base_z)
    else:
        # On mixed terrain, use the ray hit nearest the base instead of averaging the
        # entire forward-looking grid (which may already include the next stair).
        sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
        ray_hits_w = sensor.data.ray_hits_w
        base_xy = asset.data.root_pos_w[:, None, :2]
        nearest_ray = torch.argmin(torch.sum(torch.square(ray_hits_w[..., :2] - base_xy), dim=-1), dim=1)
        ground_z = ray_hits_w[..., 2].gather(1, nearest_ray.unsqueeze(1)).squeeze(1)
        valid_hit = torch.isfinite(ground_z) & (torch.abs(ground_z) < 1.0e6)
        # Keep a finite fallback if a ray misses; it estimates ground from the nominal base height.
        ground_z = torch.where(valid_hit, ground_z, base_z - base_height_target)

    foot_height = torch.clamp(feet_pos_w[..., 2] - ground_z.unsqueeze(1), min=0.0)
    near_ground_weight = torch.exp(-foot_height / (0.025 * base_height_target))
    return torch.sum(torch.sum(torch.square(feet_xy_vel_w), dim=-1) * near_ground_weight, dim=1)
