# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka Panda 机械臂位姿控制脚本

使用3D空间坐标 + 姿态控制机械臂末端执行器。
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

parser = argparse.ArgumentParser(description="Franka Panda 机械臂位姿控制")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--dwell_time", type=float, default=2.0)
parser.add_argument("--no_visual_markers", action="store_true", help="关闭红色目标点可视化")
parser.add_argument("--marker_radius", type=float, default=0.025, help="红色目标点球体半径(米)")
parser.add_argument("--visualize_all_envs", action="store_true", help="在所有并行环境中显示目标点")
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

    使用 ZYX 顺序（先绕Z轴yaw，再绕Y轴pitch，最后绕X轴roll）
    这是 IsaacLab 使用的标准顺序。

    Args:
        roll: 绕X轴旋转角度（弧度）
        pitch: 绕Y轴旋转角度（弧度）
        yaw: 绕Z轴旋转角度（弧度）

    Returns:
        [qw, qx, qy, qz]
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

    return [qw, qx, qy, qz]

def poses_to_quaternion(poses_euler):
    """将欧拉角位姿列表转换为四元数位姿列表

    Args:
        poses_euler: [[x, y, z, roll, pitch, yaw], ...]

    Returns:
        [[x, y, z, qw, qx, qy, qz], ...]
    """
    poses_quat = []
    for pose in poses_euler:
        x, y, z, roll, pitch, yaw = pose
        qw, qx, qy, qz = euler_to_quaternion(roll, pitch, yaw)
        # 归一化四元数
        norm = np.sqrt(qw**2 + qx**2 + qy**2 + qz**2)
        qw, qx, qy, qz = qw/norm, qx/norm, qy/norm, qz/norm
        poses_quat.append([x, y, z, qw, qx, qy, qz])
    return poses_quat

# =============================================================================
# 目标位姿配置 (修改这里来设置目标)
# 格式: [x, y, z, roll, pitch, yaw] (位置 + 欧拉角，单位：弧度)
# 工作空间: X[0.2~0.8m], Y[-0.4~0.4m], Z[0.1~0.5m]
#
# 欧拉角说明:
#   Roll=3.14 (绕X轴180度) - 末端朝下
# =============================================================================

# 测试沿X轴运动 (Y=0, Z=0.35 固定)
# DEFAULT_TARGET_POSES_EULER = [
#     [0.3, 0.0, 0.35,  3.14, 0, 0],    # 点1: X=0.3
#     [0.4, 0.0, 0.35,  3.14, 0, 0],    # 点2: X=0.4
#     [0.5, 0.0, 0.35,  3.14, 0, 0],    # 点3: X=0.5
#     [0.6, 0.0, 0.35,  3.14, 0, 0],    # 点4: X=0.6
#     [0.5, 0.0, 0.35,  3.14, 0, 0],    # 点5: X=0.5
#     [0.3, 0.0, 0.35,  3.14, 0, 0],    # 点6: X=0.3 (回到原点)
# ]

# 测试沿Y轴运动 (X=0.4, Z=0.35 固定)
# DEFAULT_TARGET_POSES_EULER = [
#     [0.4, -0.2, 0.35,  3.14, 0, 0],    # 点1: Y=-0.2
#     [0.4, 0.0, 0.35,   3.14, 0, 0],    # 点2: Y=0.0
#     [0.4, 0.2, 0.35,   3.14, 0, 0],    # 点3: Y=0.2
#     [0.4, 0.0, 0.35,   3.14, 0, 0],    # 点4: Y=0.0
#     [0.4, -0.2, 0.35,  3.14, 0, 0],    # 点5: Y=-0.2
#     [0.4, 0.0, 0.35,   3.14, 0, 0],    # 点6: Y=0.0
# ]

# 测试沿Z轴运动 (X=0.4, Y=0.0 固定)
# DEFAULT_TARGET_POSES_EULER = [
#     [0.4, 0.0, 0.2,   3.14, 0, 0],    # 点1: Z=0.2
#     [0.4, 0.0, 0.3,   3.14, 0, 0],    # 点2: Z=0.3
#     [0.4, 0.0, 0.4,   3.14, 0, 0],    # 点3: Z=0.4
#     [0.4, 0.0, 0.5,   3.14, 0, 0],    # 点4: Z=0.5
#     [0.4, 0.0, 0.4,   3.14, 0, 0],    # 点5: Z=0.4
#     [0.4, 0.0, 0.2,   3.14, 0, 0],    # 点6: Z=0.2 (回到原点)
# ]

# 不规则3D点位测试 (X/Y/Z均变化)
DEFAULT_TARGET_POSES_EULER = [
    [0.32, -0.18, 0.24,  3.14, 0, 0],    # 点1: 左前低位
    [0.56, 0.12, 0.36,   3.14, 0, 0],    # 点2: 右后中位
    [0.44, -0.26, 0.46,  3.14, 0, 0],    # 点3: 左侧高位
    [0.68, 0.22, 0.30,   3.14, 0, 0],    # 点4: 远端右侧
    [0.38, 0.28, 0.42,   3.14, 0, 0],    # 点5: 近端右侧高位
    [0.60, -0.10, 0.22,  3.14, 0, 0],    # 点6: 远端左侧低位
]

# 转换为四元数格式
DEFAULT_TARGET_POSES = poses_to_quaternion(DEFAULT_TARGET_POSES_EULER)

# 打印转换结果（调试用）
print("[DEBUG] 四元数转换结果:")
for i, (euler, quat) in enumerate(zip(DEFAULT_TARGET_POSES_EULER, DEFAULT_TARGET_POSES)):
    print(f"  点{i+1}: 欧拉角(r,p,y)=({euler[3]:.3f}, {euler[4]:.3f}, {euler[5]:.3f}) -> 四元数(qw,qx,qy,qz)=({quat[3]:.4f}, {quat[4]:.4f}, {quat[5]:.4f}, {quat[6]:.4f})")

# =============================================================================
# 主函数
# =============================================================================
def main():
    env_cfg = FrankaPoseEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env = gym.make("Isaac-Lab-robotic_arm-Franka-Pose-Control-v0", cfg=env_cfg)
    print(f"[INFO] 环境: {env.unwrapped.num_envs}, 设备: {env.unwrapped.device}")
    print(f"[INFO] 目标点数: {len(DEFAULT_TARGET_POSES)}, 停留时间: {args_cli.dwell_time}s")

    env.reset()

    target_markers = None
    current_target_marker = None
    if not args_cli.no_visual_markers:
        target_positions = torch.tensor(
            [pose[:3] for pose in DEFAULT_TARGET_POSES],
            dtype=torch.float32,
            device=env.unwrapped.device,
        )
        target_markers = make_red_sphere_markers("/Visuals/FrankaPointTargets", args_cli.marker_radius)
        target_markers.visualize(
            translations=env_local_positions_to_world(
                target_positions,
                env,
                visualize_all_envs=args_cli.visualize_all_envs,
            )
        )

        current_target_marker = make_red_sphere_markers(
            "/Visuals/FrankaCurrentPointTarget",
            args_cli.marker_radius * 1.5,
        )
        current_target_marker.visualize(
            translations=env_local_positions_to_world(
                target_positions[0],
                env,
                visualize_all_envs=args_cli.visualize_all_envs,
            )
        )
        print(
            f"[INFO] 红色目标点可视化已启用: radius={args_cli.marker_radius:.3f}, "
            f"all_envs={args_cli.visualize_all_envs}"
        )

    current_idx = 0
    dwell_timer = 0.0
    step_count = 0
    max_steps = 100000
    # 计算实际控制步长: decimation * physics_dt
    control_dt = env.unwrapped.cfg.decimation * env.unwrapped.physics_dt
    print(f"[INFO] 控制步长: {control_dt:.4f}s (decimation={env.unwrapped.cfg.decimation}, physics_dt={env.unwrapped.physics_dt:.4f})")
    print("[INFO] 开始仿真...")

    while simulation_app.is_running() and step_count < max_steps:
        with torch.inference_mode():
            # 获取当前目标位姿
            target_pose = DEFAULT_TARGET_POSES[current_idx]

            # 构建位姿命令: [x, y, z, qw, qx, qy, qz]
            action = torch.tensor(target_pose, dtype=torch.float32, device=env.unwrapped.device).unsqueeze(0).expand(args_cli.num_envs, -1)

            env.step(action)
            step_count += 1
            dwell_timer += control_dt

            # 停留足够时间后切换到下一个点
            if dwell_timer >= args_cli.dwell_time:
                dwell_timer = 0.0
                current_idx = (current_idx + 1) % len(DEFAULT_TARGET_POSES)
                pose = DEFAULT_TARGET_POSES[current_idx]
                euler = DEFAULT_TARGET_POSES_EULER[current_idx]
                if current_target_marker is not None:
                    current_target_marker.visualize(
                        translations=env_local_positions_to_world(
                            torch.tensor(pose[:3], dtype=torch.float32, device=env.unwrapped.device),
                            env,
                            visualize_all_envs=args_cli.visualize_all_envs,
                        )
                    )
                print(f"[INFO] 切换到点 {current_idx + 1}: pos=({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f}), rpy=({euler[3]:.2f}, {euler[4]:.2f}, {euler[5]:.2f}) rad")

        if step_count % 500 == 0:
            print(f"[INFO] Step {step_count}, 点 {current_idx + 1}/{len(DEFAULT_TARGET_POSES)}")

    env.close()
    print(f"[INFO] 仿真结束: {step_count} 步")

if __name__ == "__main__":
    main()
    simulation_app.close()
