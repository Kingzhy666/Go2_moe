"""保守的 Go2 MoE 多地形训练场。

这不是参考配置的完整复刻。参考配置中的 20--28 cm 波浪、25 cm 台阶和
27 cm 障碍对第一轮训练过难；本配置只保留平地、缓坡、低起伏和低台阶，
让策略先学会“看见地形后稳定通过”。
"""

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg


MOE_TERRAIN_CFG = TerrainGeneratorCfg(
    # 每一块子地形为 9 m × 9 m。每一行代表一个难度等级，每一列代表一种地形类型。
    size=(9.0, 9.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        # 40%：保留已经学会的平地步态，避免策略忘掉基础走路。
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.40),
        # 25%：上坡和下坡各一半。0.05--0.20 rad 约为 3--11 度，适合作为第一阶段。
        "slope_up": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.125,
            slope_range=(0.05, 0.20),
            platform_width=3.0,
            border_width=0.25,
        ),
        "slope_down": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.125,
            slope_range=(0.05, 0.20),
            platform_width=3.0,
            border_width=0.25,
        ),
        # 20%：连续起伏和小随机高度变化。两者的最高高度只有几厘米。
        "wave": terrain_gen.HfWaveTerrainCfg(
            proportion=0.10,
            amplitude_range=(0.015, 0.04),
            num_waves=3,
            border_width=0.25,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.10,
            noise_range=(-0.015, 0.015),
            noise_step=0.005,
            downsampled_scale=0.2,
            border_width=0.25,
        ),
        # 15%：仅低台阶。先不加入随机障碍、石阵和沟壑，避免第一版难度过高。
        "stairs_up": terrain_gen.HfInvertedPyramidStairsTerrainCfg(
            proportion=0.075,
            step_height_range=(0.02, 0.06),
            step_width=0.31,
            platform_width=3.0,
            border_width=0.25,
        ),
        "stairs_down": terrain_gen.HfPyramidStairsTerrainCfg(
            proportion=0.075,
            step_height_range=(0.02, 0.06),
            step_width=0.31,
            platform_width=3.0,
            border_width=0.25,
        ),
    },
)
