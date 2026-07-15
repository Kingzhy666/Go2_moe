# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from go2_first.assets.robot.unitree import UNITREE_GO2_CFG

from . import mdp

JOINT_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]

##
# Scene definition
##


@configclass
class Go2SceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        # terrain_type="generator",
        terrain_type="plane",   #先训练一个平地
        # terrain_generator=ROUGH_TERRAINS_CFG,
        max_init_terrain_level=5,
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
    # robots
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # 平地 V2 不使用高度扫描器；多地形版本在 terrains_env_cfg.py 中启用它。
    height_scanner = None
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=0.0,
        heading_command=False,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            # 先训练x轴方向的   实验一开始
            lin_vel_x=(0.2, 1.2), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        ),
        #  后续训练可以到达的上限    限制机器狗速度指令能够扩展到的最大范围
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.2, 2.0),      # 前进速度范围：0.2～2.0 m/s
            lin_vel_y=(-0.3, 0.3),     # 左右横移速度范围：-0.3～0.3 m/s
            ang_vel_z=(-1.0, 1.0),     # 左右转弯角速度：-1.0～1.0 rad/s
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    # 目标关节角 = 默认站立角 + 0.25 * 策略动作。
    # clip 作用于最终的目标关节角，用于隔离策略发散时的异常动作。
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        scale=0.25,
        use_default_offset=True,
        clip={
            ".*_hip_joint": (-0.45, 0.45),
            "F[L,R]_thigh_joint": (0.35, 1.25),
            "R[L,R]_thigh_joint": (0.55, 1.45),
            ".*_calf_joint": (-2.00, -1.00),
        },
        preserve_order=True,
    )


@configclass
class MoEActionsCfg(ActionsCfg):
    """MoE 平地实验专用的保守动作范围。

    hip 的动作幅度减半，用来降低髋关节向内/向外甩得过大的概率，从而帮助抑制内八。
    注意：clip 裁剪的是“默认站立角 + 网络动作”之后的最终目标角，不是 [-1, 1] 的网络输出。
    """

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,
        scale={
            # 髋关节控制腿的左右张开，内八问题首先在这里做更保守的限制。
            ".*_hip_joint": 0.125,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
        },
        use_default_offset=True,
        clip={
            ".*_hip_joint": (-0.45, 0.45),
            "F[L,R]_thigh_joint": (0.35, 1.25),
            "R[L,R]_thigh_joint": (0.55, 1.45),
            ".*_calf_joint": (-2.00, -1.00),
        },
        preserve_order=True,
    )

@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        # 普通 Go2-Flat-v0 同样不把仿真线速度交给可部署 Actor。
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)
        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class _ActorProprioceptionCfg(ObsGroup):
    """MoE Actor 的单帧身体感觉，共 45 维。

    3(角速度) + 3(重力方向) + 3(速度指令) +
    12(关节位置) + 12(关节速度) + 12(上一动作) = 45。

    故意不包含 ``base_lin_vel``。仿真中可以直接读取线速度，但实机上若没有
    状态估计器就不能可靠获得它；Actor 从训练到部署都只使用这里可获取的量。
    """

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
class MoEObservationsCfg:
    """三个观测组：Actor 历史 ``policy``、Actor 当前帧 ``single_obs``、Critic。"""

    @configclass
    class PolicyCfg(_ActorProprioceptionCfg):
        def __post_init__(self):
            super().__post_init__()
            # 10 帧 × 45 维 = 450 维，专门送入 MoE Encoder，提供步态相位和运动趋势。
            self.history_length = 10
            self.flatten_history_dim = True

    @configclass
    class SingleObsCfg(_ActorProprioceptionCfg):
        # 不设置 history_length，所以这里只有最新的 1 帧、45 维可部署本体观测。
        pass

    @configclass
    class CriticCfg(ObsGroup):
        # Critic 训练时可使用真实线速度；它不参与 Actor 推理，因此不会破坏 sim-to-real。
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        # 加速度和实际施加的关节力矩有助于 Critic 更准确评估“当前状态是否稳定”。
        # 这两项也是训练特权信息，绝不会传入 Actor。
        joint_acc = ObsTerm(func=mdp.joint_acc)
        joint_torque = ObsTerm(func=mdp.joint_effort)
        # 接触力只给 Critic；四只脚各有 x/y/z 三个分量，共 12 维。
        foot_contact_forces = ObsTerm(
            func=mdp.foot_contact_forces,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    # 环境实际输出的三个 key。名称与论文/部署习惯一致：policy、critic、single_obs。
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    single_obs: SingleObsCfg = SingleObsCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # startup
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

    # reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
        },
    )



@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.75, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # -- penalties
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.05,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*foot"),
            "command_name": "base_velocity",
            "threshold": 0.3,
        },
    )
    # 限制那些本来不应该着地的身体部位不要乱碰?
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-5.0,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]),
        },
    )
    # -- optional penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-0.0002)
    base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=-30.0,
        params={
            "target_height": 0.38,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    feet_slip = RewTerm(
        func=mdp.feet_slip,
        weight=-0.04,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )


@configclass
class MoEFlatRewardsCfg(RewardsCfg):
    """平地 MoE 的自然步态软约束：不指定步态，只减少拖脚和突变动作。"""

    # 二阶动作差分：限制“动作变化趋势”突然折返，和已有 action_rate_l2 互补。
    # 权重低于 action_rate_l2，避免平地起步或加速时动作被过度压平。
    action_smoothness_l2 = RewTerm(func=mdp.ActionSmoothnessL2, weight=-0.002)

    # 脚接近地面时快速水平摆动会被惩罚，鼓励先抬脚、再向前摆，减少拖脚。
    # 平地没有 height scanner，奖励函数已按 world z=0 的平面安全处理。
    feet_regulation = RewTerm(
        func=mdp.feet_regulation,
        weight=-0.02,
        params={
            "base_height_target": 0.38,
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )

    # 小的功率惩罚减少暴力蹬地和无意义的大幅摆腿；不是让机器人“尽量不动”。
    joint_power = RewTerm(func=mdp.joint_power, weight=-1.0e-5)

    hip_joint_deviation_l1 = RewTerm(
        # 惩罚髋关节偏离默认站姿太多；权重很小，不会要求机器人完全不摆腿。
        func=mdp.joint_deviation_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")},
    )

    # 大腿/小腿只做比髋关节更轻的约束，保留正常屈膝和迈步所需的活动范围。
    thigh_calf_joint_deviation_l1 = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_(thigh|calf)_joint")},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the M、DP."""
    
    lin_vel_cmd_levels = CurrTerm(
        func=mdp.lin_vel_cmd_levels
    )
    terrain_levels = None



##
# Environment configuration
##


@configclass
class GO2FlatEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: Go2SceneCfg = Go2SceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 20.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class Go2MoEFlatV2EnvCfg(GO2FlatEnvCfg):
    """V2：继承普通平地环境，只替换观测、动作和奖励三项。"""

    # 这三行是 Go2-MOE-v0 与 Go2-Flat-v0 的主要环境差异。
    observations: MoEObservationsCfg = MoEObservationsCfg()
    actions: MoEActionsCfg = MoEActionsCfg()
    rewards: MoEFlatRewardsCfg = MoEFlatRewardsCfg()
