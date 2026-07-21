from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy_exp",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)

def terrain_levels_vel(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """根据机器人在当前 episode 内的行走表现调整地形等级。

    注意：这个函数不是直接修改地形网格的高度，而是修改每个环境使用的
    ``terrain_levels``，然后把该环境的 ``env_origin`` 换到对应难度的地形行。
    """

    # 取得机器人实体；这里的 asset_cfg 默认指向场景中的 "robot"。
    asset = env.scene[asset_cfg.name]

    # TerrainImporter 内部维护 terrain_levels、terrain_types 和 env_origins。
    terrain = env.scene.terrain

    # 获取当前 episode 的速度指令，例如 (lin_vel_x, lin_vel_y, ang_vel_z)。
    command = env.command_manager.get_command("base_velocity")

    # 计算机器人相对于当前环境起点的二维位移距离，单位是米。
    # 这里使用的是欧氏距离，不是仅沿 x 轴的前进距离。
    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)

    # 当前子地形沿 x 轴长度为 8 m，因此走出 4 m 就视为完成当前等级。
    # move_up=True 会让 TerrainImporter 把该环境切换到更高一级地形。
    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2

    # 如果实际位移小于“指令期望位移”的一半，则认为当前等级太难，降一级。
    # 例如：指令速度 0.5 m/s、episode 20 s，则期望位移为 10 m，
    # 实际位移小于 5 m 时会触发降级。
    move_down = distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5

    # 升级优先：同一个环境不能在一次更新中同时升级和降级。
    move_down *= ~move_up

    # 根据 move_up/move_down 修改 terrain_levels，并同步更新 env_origins。
    # 等级达到最后一行后，IsaacLab 会将该环境随机放回已有地形等级。
    terrain.update_env_origins(env_ids, move_up, move_down)

    # CurriculumManager 会记录这个返回值，用于日志显示平均地形等级。
    return torch.mean(terrain.terrain_levels.float())
