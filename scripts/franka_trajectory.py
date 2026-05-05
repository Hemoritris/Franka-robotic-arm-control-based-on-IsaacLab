# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka Panda 机械臂轨迹控制脚本

在水平面上绘制8字和椭圆轨迹。
直接使用 IsaacLab 的位姿控制模式，让内置IK处理坐标转换。

工作空间范围（Franka Panda 7-DOF）：
- X: 0.2 ~ 0.8m (前后)
- Y: -0.4 ~ 0.4m (左右)
- Z: 0.1 ~ 0.5m (上下)

位姿格式: [x, y, z, roll, pitch, yaw] (位置 + 欧拉角，单位：弧度)
"""

# =============================================================================
# 启动 IsaacLab
# =============================================================================
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Franka Panda 机械臂轨迹控制")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--trajectory_type", type=str, default="figure8", choices=["figure8", "ellipse"])
parser.add_argument("--trajectory_duration", type=float, default=3.0, help="完成一次轨迹的时间(秒)")
parser.add_argument("--trajectory_center", type=float, nargs=3, default=[0.4, 0.0, 0.35], help="轨迹中心点 (X Y Z)")
parser.add_argument("--trajectory_amplitude", type=float, nargs=3, default=[0.12, 0.18, 0.0], help="轨迹幅值 (X Y Z)，Z=0表示在水平面上")
parser.add_argument("--no_visual_markers", action="store_true", help="关闭红色轨迹可视化")
parser.add_argument("--marker_radius", type=float, default=0.025, help="红色轨迹点球体半径(米)")
parser.add_argument("--trajectory_marker_count", type=int, default=120, help="用于绘制轨迹的红色球体数量")
parser.add_argument("--visualize_all_envs", action="store_true", help="在所有并行环境中显示轨迹点")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
import numpy as np

import robotic_arm.tasks  # noqa: F401
from robotic_arm.tasks.manager_based.robotic_arm import FrankaPoseEnvCfg
from marker_utils import env_local_positions_to_world, make_red_sphere_markers

# =============================================================================
# 工具函数：欧拉角转四元数
# =============================================================================
def euler_to_quaternion(roll, pitch, yaw):
    """将欧拉角 (roll, pitch, yaw) 转换为四元数 (qw, qx, qy, qz)

    使用 ZYX 顺序。
    """
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    # 归一化
    norm = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
    return [qw/norm, qx/norm, qy/norm, qz/norm]

def pose_euler_to_quat(x, y, z, roll, pitch, yaw):
    """将欧拉角位姿转换为四元数位姿 [x, y, z, qw, qx, qy, qz]"""
    qw, qx, qy, qz = euler_to_quaternion(roll, pitch, yaw)
    return [x, y, z, qw, qx, qy, qz]

# =============================================================================
# 轨迹生成器
# =============================================================================
class TrajectoryGenerator:
    """轨迹生成器 - 生成8字和椭圆轨迹（在水平面上）"""

    def __init__(self, trajectory_type="figure8", center=(0.4, 0.0, 0.35),
                 amplitude=(0.1, 0.1, 0.0), duration=10.0, num_points=500):
        """
        Args:
            trajectory_type: "figure8" 或 "ellipse"
            center: 轨迹中心点 (x, y, z)
            amplitude: 轨迹幅值 (x, y, z)，Z=0表示在水平面上
            duration: 完成一次轨迹的时间(秒)
            num_points: 轨迹点数
        """
        self.trajectory_type = trajectory_type
        self.center = np.array(center, dtype=np.float32)
        self.amplitude = np.array(amplitude, dtype=np.float32)
        self.duration = duration
        self.num_points = num_points
        self.t = np.linspace(0, 2 * np.pi, num_points)
        self.positions = self._generate_positions()

    def _generate_positions(self):
        """生成轨迹位置 - 在水平面上"""
        t = self.t
        if self.trajectory_type == "figure8":
            # 8字轨迹 (Lemniscate of Bernoulli) - 保持Z固定（水平面）
            x = self.center[0] + self.amplitude[0] * np.sin(t)
            y = self.center[1] + self.amplitude[1] * np.sin(t) * np.cos(t)
            z = self.center[2] * np.ones_like(t)  # Z固定在center[2]高度
        else:  # ellipse
            x = self.center[0] + self.amplitude[0] * np.cos(t)
            y = self.center[1] + self.amplitude[1] * np.sin(t)
            z = self.center[2] * np.ones_like(t)  # Z固定在center[2]高度

        positions = np.stack([x, y, z], axis=1)
        return positions.astype(np.float32)

    def get_position_at_time(self, time):
        """根据时间获取轨迹位置"""
        t_normalized = (time % self.duration) / self.duration * 2 * np.pi
        idx = int((t_normalized / (2 * np.pi)) * (self.num_points - 1))
        idx = np.clip(idx, 0, self.num_points - 1)
        return self.positions[idx]

    def get_position_at_index(self, idx):
        """根据索引获取轨迹位置"""
        idx = np.clip(idx, 0, self.num_points - 1)
        return self.positions[idx]

# =============================================================================
# 主函数
# =============================================================================
def main():
    env_cfg = FrankaPoseEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env = gym.make("Isaac-Lab-robotic_arm-Franka-Pose-Control-v0", cfg=env_cfg)
    print(f"[INFO] 环境: {env.unwrapped.num_envs}, 设备: {env.unwrapped.device}")
    print(f"[INFO] 轨迹类型: {args_cli.trajectory_type}")
    print(f"[INFO] 中心点: ({args_cli.trajectory_center[0]:.2f}, {args_cli.trajectory_center[1]:.2f}, {args_cli.trajectory_center[2]:.2f})")
    print(f"[INFO] 幅值: ({args_cli.trajectory_amplitude[0]:.2f}, {args_cli.trajectory_amplitude[1]:.2f}, {args_cli.trajectory_amplitude[2]:.2f})")
    print(f"[INFO] 周期: {args_cli.trajectory_duration}s")

    env.reset()

    # 创建轨迹生成器
    trajectory = TrajectoryGenerator(
        trajectory_type=args_cli.trajectory_type,
        center=tuple(args_cli.trajectory_center),
        amplitude=tuple(args_cli.trajectory_amplitude),
        duration=args_cli.trajectory_duration,
    )

    trajectory_markers = None
    current_target_marker = None
    if not args_cli.no_visual_markers:
        marker_count = max(1, args_cli.trajectory_marker_count)
        marker_indices = np.linspace(0, trajectory.num_points, marker_count, endpoint=False, dtype=np.int64)
        marker_positions = torch.tensor(
            trajectory.positions[marker_indices],
            dtype=torch.float32,
            device=env.unwrapped.device,
        )

        trajectory_markers = make_red_sphere_markers("/Visuals/FrankaTrajectoryTargets", args_cli.marker_radius)
        trajectory_markers.visualize(
            translations=env_local_positions_to_world(
                marker_positions,
                env,
                visualize_all_envs=args_cli.visualize_all_envs,
            )
        )

        current_target_marker = make_red_sphere_markers(
            "/Visuals/FrankaCurrentTrajectoryTarget",
            args_cli.marker_radius * 1.5,
        )
        current_target_marker.visualize(
            translations=env_local_positions_to_world(
                marker_positions[0],
                env,
                visualize_all_envs=args_cli.visualize_all_envs,
            )
        )
        print(
            f"[INFO] 红色轨迹可视化已启用: markers={marker_count}, "
            f"radius={args_cli.marker_radius:.3f}, all_envs={args_cli.visualize_all_envs}"
        )

    # 末端姿态: Roll=3.14 (绕X轴180度)，使末端朝下
    roll, pitch, yaw = 3.14, 0.0, 0.0

    elapsed_time = 0.0
    step_count = 0
    max_steps = 100000
    control_dt = env.unwrapped.cfg.decimation * env.unwrapped.physics_dt

    print(f"[INFO] 控制步长: {control_dt:.4f}s")
    print("[INFO] 开始仿真...")

    while simulation_app.is_running() and step_count < max_steps:
        with torch.inference_mode():
            # 获取当前轨迹位置
            target_3d = trajectory.get_position_at_time(elapsed_time)

            # 转换为位姿命令
            target_pose = pose_euler_to_quat(
                target_3d[0], target_3d[1], target_3d[2],
                roll, pitch, yaw
            )

            # 构建动作
            action = torch.tensor(target_pose, dtype=torch.float32, device=env.unwrapped.device)
            action = action.unsqueeze(0).expand(args_cli.num_envs, -1)

            env.step(action)
            step_count += 1
            elapsed_time += control_dt
            if current_target_marker is not None:
                current_target_marker.visualize(
                    translations=env_local_positions_to_world(
                        target_3d,
                        env,
                        visualize_all_envs=args_cli.visualize_all_envs,
                    )
                )

        # 每圈完成时打印进度
        if step_count % 500 == 0:
            cycle = int(elapsed_time / trajectory.duration) + 1
            t_normalized = (elapsed_time % trajectory.duration) / trajectory.duration
            print(f"[INFO] Step {step_count}, 周期{cycle}, 进度{int(t_normalized*100)}%, 位置({target_3d[0]:.3f}, {target_3d[1]:.3f}, {target_3d[2]:.3f})")

    env.close()
    print(f"[INFO] 仿真结束: {step_count} 步")

if __name__ == "__main__":
    main()
    simulation_app.close()
