# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Franka Panda 机械臂控制环境配置

支持两种控制模式：
1. 点位控制 (Joint Position Control) - 控制机械臂位姿到设置的点位
2. 位姿控制 (Differential IK Pose Control) - 控制机械臂进行绘制8字和椭圆
"""

import math
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions import JointPositionActionCfg, DifferentialInverseKinematicsActionCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import mdp

##
# 预定义配置
##

# 导入Franka Panda高位姿PD控制配置
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG  # isort:skip


##
# 场景定义
##


@configclass
class FrankaSceneCfg(InteractiveSceneCfg):
    """Franka机器人场景配置"""

    # 地面
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # Franka机器人
    robot: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 灯光
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


##
# 动作配置 - 点位控制 (关节位置控制)
##


@configclass
class PointActionsCfg:
    """点位控制动作配置 - 直接控制关节目标位置"""

    arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        scale=1.0,
        use_default_offset=False,
    )


##
# 观测配置
##


@configclass
class ObservationsCfg:
    """MDP观测配置"""

    @configclass
    class PolicyCfg(ObsGroup):
        """策略观测组"""

        # 观测项（顺序保持）
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)      # 关节位置(相对)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)      # 关节速度(相对)

        def __post_init__(self) -> None:
            self.enable_corruption = False      # 禁用观测噪声
            self.concatenate_terms = True        # 拼接所有观测项

    # 观测组
    policy: PolicyCfg = PolicyCfg()


##
# 事件配置
##


@configclass
class EventCfg:
    """事件配置 - 用于环境重置等事件"""

    # 重置机器人关节到默认位置
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"]),
            "position_range": (-0.1, 0.1),     # 位置随机偏移范围
            "velocity_range": (-0.05, 0.05),    # 速度随机范围
        },
    )


##
# 奖励配置
##


@configclass
class RewardsCfg:
    """奖励配置 - 用于点位控制环境

    注意: 本项目不使用强化学习，奖励仅用于监控和控制效果评估。
    """

    # (1) 持续运行奖励 - 每步给予正值奖励鼓励长期运行
    alive = RewTerm(func=mdp.is_alive, weight=1.0)

    # (2) 关节位置跟踪 - 惩罚与目标位置的偏差
    joint_pos_tracking = RewTerm(
        func=mdp.joint_pos_target_l2,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"]), "target": 0.0},
    )

    # (3) 关节速度惩罚 - 惩罚过大速度，鼓励平滑运动
    joint_vel = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
    )


@configclass
class TerminationsCfg:
    """终止条件配置"""

    # (1) 超时终止 - episode达到最大时长后终止
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


##
# 环境配置 - 点位控制
##


@configclass
class FrankaPointEnvCfg(ManagerBasedRLEnvCfg):
    """Franka点位控制环境配置"""

    # 场景设置
    scene: FrankaSceneCfg = FrankaSceneCfg(num_envs=128, env_spacing=2.0)
    # 基础设置
    observations: ObservationsCfg = ObservationsCfg()
    actions: PointActionsCfg = PointActionsCfg()
    events: EventCfg = EventCfg()
    # MDP设置
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # 后处理初始化
    def __post_init__(self) -> None:
        """环境配置后处理"""
        # 通用设置
        self.decimation = 2                        # 控制频率倍乘(控制输出间隔)
        self.episode_length_s = 120.0              # Episode最大时长(秒) - 足够完成多个循环
        # 渲染器设置
        self.viewer.eye = (2.5, 2.5, 2.5)          # 相机位置
        # 仿真设置
        self.sim.dt = 1 / 120                       # 物理仿真步长
        self.sim.render_interval = self.decimation  # 渲染间隔


##
# 动作配置 - 位姿控制 (微分IK控制)
##


@configclass
class PoseActionsCfg:
    """位姿控制动作配置 - 通过微分IK控制末端执行器位姿"""

    arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_hand",                     # 末端执行器名称
        controller=DifferentialIKControllerCfg(
            command_type="pose",                     # 完整位姿控制(位置+姿态)
            use_relative_mode=False,                 # 绝对坐标模式
            ik_method="dls",                         # 阻尼最小二乘法
            ik_params={"lambda_val": 0.05},         # 阻尼系数(增大提高稳定性)
        ),
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
            pos=[0.0, 0.0, 0.107]                   # 末端执行器偏移(相对于panda_hand)
        ),
    )


@configclass
class PoseRewardsCfg:
    """奖励配置 - 用于位姿控制环境"""

    # (1) 持续运行奖励
    alive = RewTerm(func=mdp.is_alive, weight=1.0)

    # (2) 关节速度惩罚 - 抑制抖动
    joint_vel = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
    )


##
# 环境配置 - 位姿控制
##


@configclass
class FrankaPoseEnvCfg(ManagerBasedRLEnvCfg):
    """Franka位姿控制环境配置 - 支持8字/椭圆轨迹"""

    # 场景设置
    scene: FrankaSceneCfg = FrankaSceneCfg(num_envs=128, env_spacing=2.0)
    # 基础设置
    observations: ObservationsCfg = ObservationsCfg()
    actions: PoseActionsCfg = PoseActionsCfg()
    events: EventCfg = EventCfg()
    # MDP设置
    rewards: PoseRewardsCfg = PoseRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # 后处理初始化
    def __post_init__(self) -> None:
        """环境配置后处理"""
        # 通用设置
        self.decimation = 2
        self.episode_length_s = 20.0               # 位姿控制需要更长时间完成轨迹
        # 渲染器设置
        self.viewer.eye = (2.5, 2.5, 2.5)
        # 仿真设置
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
