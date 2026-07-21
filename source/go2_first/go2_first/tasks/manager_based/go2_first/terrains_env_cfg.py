# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Go2-MOE-v1 的完整多地形环境配置。

本文件不继承 ``velocity_env_cfg.py`` 中的任何配置类。这样 v1 的地形、扫描器、
观测、奖励和课程都集中在这里；修改多地形实验时不会意外影响平地 V2。
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from go2_first.assets.robot.unitree import UNITREE_GO2_CFG

from . import mdp
from .mdp.terrains import COBBLESTONE_ROAD_CFG


# 固定 12 维策略动作的关节顺序，便于检查每一维动作对应哪条腿。
JOINT_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]


@configclass
class Go2MoETerrainSceneCfg(InteractiveSceneCfg):
    """混合地形、Go2、接触传感器和高度扫描器。"""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=COBBLESTONE_ROAD_CFG,
        # 初始等级从 0--2 随机选择；这不是最大等级。
        # 如果改成 5，训练一开始就会从 0--5 级随机开始，难度会明显变大。
        max_init_terrain_level=2,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 从机身上方垂直向下扫描。yaw 对齐表示机器人转身时扫描网格也跟随机器人转向。
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    height_scanner_small = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.4, 0.3]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class MoETerrainCommandsCfg:
    """复杂地形训练：前进速度 0--2.0 m/s，并加入缓和的转向命令。"""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            # 前进速度范围：0--2.0 m/s；不采样倒退速度。
            lin_vel_x=(0.0, 2.0),
            # 第一阶段仍不要求横向平移，避免同时学习侧移和转向。
            lin_vel_y=(0.0, 0.0),
            # 角速度范围：-0.5--0.5 rad/s，适合先在复杂地形中学习转弯。
            # heading_command=False 时，这里直接作为 yaw 角速度指令使用。
            ang_vel_z=(-0.5, 0.5),
        ),
        # 课程允许达到的最大范围；必须覆盖 ranges，否则课程会被限制住。
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 2.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5),
        ),
    )


@configclass
class MoETerrainActionsCfg:
    """12 个关节位置增量动作，hip 幅度更小以抑制内八趋势。"""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        scale={
            ".*_hip_joint": 0.125,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
        },
        use_default_offset=True,
        # 这里裁剪的是“默认站姿 + 动作”后的目标关节角，而不是原始网络输出。
        clip={
            ".*_hip_joint": (-0.25, 0.25),
            "F[L,R]_thigh_joint": (0.35, 1.25),
            "R[L,R]_thigh_joint": (0.55, 1.45),
            ".*_calf_joint": (-2.00, -1.00),
        },
        preserve_order=True,
    )


@configclass
class MoETerrainObservationsCfg:
    """三个观测组：Actor 历史 ``policy``、当前帧 ``single_obs``、特权 Critic。"""

    @configclass
    class PolicyCfg(ObsGroup):
        """只记录可部署本体感觉历史：10 帧 × 45 维 = 450 维，送入 MoE Encoder。"""

        # Actor 不使用 base_lin_vel：实机没有可靠状态估计时也能维持同一套输入。
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 10
            self.flatten_history_dim = True

    @configclass
    class SingleObsCfg(ObsGroup):
        """Actor 当前帧的 45 维可部署本体感觉。"""

        # 与 policy 的单帧内容完全相同；Actor 不读取 height_scan，保证实机只需本体传感器。
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Critic 只训练时使用：无噪声状态、接触力和无噪声 height scan。"""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        # 以下三项是 Critic 的特权状态；Actor 与部署导出都不会使用它们。
        joint_acc = ObsTerm(func=mdp.joint_acc)
        joint_torque = ObsTerm(func=mdp.joint_effort)
        # 接触力只给 Critic；四只脚各有 x/y/z 三个分量，共 12 维。
        foot_contact_forces = ObsTerm(
            func=mdp.foot_contact_forces,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )
        # 高度扫描只给 Critic 辅助评估地形难度和当前状态，Actor/实机部署均不使用。
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-1.0, 1.0),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    single_obs: SingleObsCfg = SingleObsCfg()


@configclass
class MoETerrainEventCfg:
    """只保留必要随机化与干净的 reset，便于先分析地形和 height scan 的效果。"""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.6, 0.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (0.0, 0.0),
            "torque_range": (0.0, 0.0),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )

@configclass
class MoETerrainRewardsCfg:
    """多地形速度跟踪奖励与稳定性惩罚。"""

    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=2.0, params={"command_name": "base_velocity", "std": math.sqrt(0.5)}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.sqrt(0.5)}
    )
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-4)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    # 与 action_rate_l2 配合，避免动作频繁急转折；多地形中使用保守权重以保留跨台阶能力。
    # 惩罚动作二阶突变，减少腿部突然折返、抽动
    action_smoothness_l2 = RewTerm(func=mdp.ActionSmoothnessL2, weight=-0.01)
    # feet_air_time = RewTerm(
    #     func=mdp.feet_air_time,
    #     weight=0.05,
    #     params={
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot"),
    #         "command_name": "base_velocity",
    #         "threshold": 0.3,
    #     },
    # )
    feet_air_time = None
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "threshold": 5.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]),
        },
    )
    # flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    flat_orientation_l2 = None
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-0.0002)
    # 目标高度相对扫描到的脚下地形计算，因而上坡/台阶时不会错误地要求世界 z 恒为 0.38。
    base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=-1.0,
        params={
            "target_height": 0.38,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("height_scanner_small"),
        },
    )
    # feet_slip = RewTerm(
    #     func=mdp.feet_slip,
    #     weight=-0.04,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
    #     },
    # )
    feet_slip = None
    # 鼓励摆动腿先抬离地面再向前摆，降低扫地、踢台阶和落脚生硬的概率。
    # height_scanner 只在奖励计算中辅助估计地面高度，不会传入 Actor。
    # 摆动脚靠近地面时，不允许快速向前扫；鼓励“先抬脚、再摆腿、再落脚”，减少拖脚和踢台阶。
    feet_regulation = RewTerm(
        func=mdp.feet_regulation,
        weight=-0.01,
        params={
            "base_height_target": 0.38,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )
    # 轻微节能，减少不必要的大力摆腿；不使用过大的权重，避免削弱障碍跨越。
    # 轻微惩罚暴力蹬地和不必要的大幅摆腿。
    joint_power = RewTerm(func=mdp.joint_power, weight=-2e-5)
    # 轻微保持 hip 接近默认张开角，帮助降低内八趋势，但不限制正常摆腿。
    hip_joint_deviation_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")},
    )
    # 多地形需要更多屈膝空间，因此这里比平地使用更轻的 thigh/calf 姿态约束。
    # 轻微限制大腿、小腿长期偏离默认姿态，配合已有的髋关节惩罚改善内八、外撇和过度蜷腿
    thigh_calf_joint_deviation_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_(thigh|calf)_joint")},
    )


@configclass
class MoETerrainTerminationsCfg:
    """超时或机身碰地时结束当前 episode。"""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )


@configclass
class MoETerrainCurriculumCfg:
    """速度保持在固定范围；根据行走距离调整 terrain difficulty。"""

    # 速度课程：根据速度跟踪奖励扩大 lin_vel_x 的范围。
    lin_vel_cmd_levels = CurrTerm(func=mdp.lin_vel_cmd_levels)

    # 地形课程：每个 episode 结束时，根据 terrain_levels_vel() 的结果升级/降级。
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class MoEAeRTerrainEnvCfg(ManagerBasedRLEnvCfg):
    """Go2-MOE-v1：完整独立的 height scan + 混合地形 MoE 环境。"""

    scene: Go2MoETerrainSceneCfg = Go2MoETerrainSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: MoETerrainObservationsCfg = MoETerrainObservationsCfg()
    actions: MoETerrainActionsCfg = MoETerrainActionsCfg()
    commands: MoETerrainCommandsCfg = MoETerrainCommandsCfg()
    rewards: MoETerrainRewardsCfg = MoETerrainRewardsCfg()
    terminations: MoETerrainTerminationsCfg = MoETerrainTerminationsCfg()
    events: MoETerrainEventCfg = MoETerrainEventCfg()
    curriculum: MoETerrainCurriculumCfg = MoETerrainCurriculumCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # 接触力每个物理步更新；height scan 每个控制步更新。
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        self.scene.height_scanner_small.update_period = self.decimation * self.sim.dt
        self.scene.contact_forces.update_period = self.sim.dt
        # 必须开启 curriculum=True，TerrainGenerator 才会按行生成递增难度的地形。
        # terrain_levels 课程项负责在训练过程中把环境切换到不同的地形行。
        self.scene.terrain.terrain_generator.curriculum = True
