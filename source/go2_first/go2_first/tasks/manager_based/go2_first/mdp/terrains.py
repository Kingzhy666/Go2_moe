"""Go2 MoE 鹅卵石路/混合障碍多地形训练场。

本配置提高非平地比例，并加入 5--7 cm 台阶和离散障碍，用来检验
MoE 策略在更有挑战性的地形上的表现。奖励函数和观测配置由环境配置文件独立控制。
"""

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg


COBBLESTONE_ROAD_CFG = TerrainGeneratorCfg(
    # 每一块子地形为 8 m × 8 m。每一行代表一个难度等级，每一列代表一种地形类型。
    size=(8.0, 8.0),
    border_width=20.0,
    # 一共有10个等级 0~9
    num_rows=10,
    # 一共有 20 种地形类型
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=None,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        # 20%：保留基础平地步态，避免训练时完全丢失平地能力。
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.20),
        # 10%：缓坡，正反方向各占 5%。
        "smooth_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, 0.04),
            platform_width=3.0,
            border_width=0.25,
        ),
        "smooth_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, 0.04),
            platform_width=3.0,
            border_width=0.25,
        ),
        # 15%：随机粗糙路面，噪声高度为 0--5 cm。
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15,
            noise_range=(0.0, 0.05),
            noise_step=0.005,
            downsampled_scale=0.2,
            border_width=0.25,
        ),
        # 35%：上下楼梯各占一部分，台阶高度为 5--7 cm。
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.20,
            step_height_range=(0.05, 0.07),
            step_width=0.31,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.07),
            step_width=0.31,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        # 20%：离散障碍，障碍高度为 5--7 cm，避免训练场大部分仍是平地。
        "discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0.20,
            obstacle_height_mode="choice",
            obstacle_width_range=(1.0, 2.0),
            obstacle_height_range=(0.05, 0.07),
            num_obstacles=20,
            platform_width=3.0,
            border_width=0.25,
        ),
    },
)
