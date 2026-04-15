# Robotic Arm Control - IsaacLab Extension

Franka Panda 机械臂控制系统，基于 IsaacLab 实现点位控制和轨迹绘制功能仿真。

## 硬件与软件环境

### 仿真用机械臂信息
- **机械臂**: Franka Panda 7-DOF 协作机械臂
- **工作空间范围**:
  - X (前后): 0.2 ~ 0.8m
  - Y (左右): -0.4 ~ 0.4m
  - Z (上下): 0.1 ~ 0.5m

### 软件依赖
- IsaacLab 
- Isaac Lab Assets (`isaaclab_assets`)
- Isaac Lab Tasks (`isaaclab_tasks`)
- Python 3.10+
- PyTorch 2.0+
- NumPy

## 项目功能

本项目实现两种机械臂控制模式：

### 1. 点位控制 (Point Control)
控制机械臂末端执行器移动到指定的3D空间位置，支持：
- 设置多个目标点位
- 末端执行器保持预设姿态
- 到达目标后自动切换下一个点

### 2. 轨迹控制 (Trajectory Control)
控制机械臂末端执行器沿预设轨迹运动，支持：
- **8字轨迹** (Lemniscate of Bernoulli)
- **椭圆轨迹** (Ellipse)
- 可配置轨迹中心点、幅值、周期
- 末端执行器保持预设状态

## 项目结构

```
robotic_arm/
├── config/
│   └── extension.toml          # IsaacLab 扩展配置
├── robotic_arm/
│   ├── __init__.py
│   └── tasks/
│       └── manager_based/
│           └── robotic_arm/
│               ├── __init__.py
│               ├── robotic_arm_env_cfg.py  # 环境配置
│               └── mdp/
│                   ├── __init__.py
│                   └── rewards.py          # 奖励与监控函数
└── scripts/
    ├── franka_point_control.py    # 点位控制脚本
    └── franka_trajectory.py       # 轨迹控制脚本
```

## 安装

1. 安装 IsaacLab (参考 [IsaacLab 官方文档](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html))

2. 安装本扩展：
```bash
cd robotic_arm
pip install -e source/robotic_arm
```

## 使用方法

### 点位控制

运行点位控制：
```bash
python scripts/franka_point_control.py --num_envs 32 --dwell_time 2.0
```

参数说明：
- `--num_envs`: 并行环境数量
- `--dwell_time`: 每个目标点停留时间(秒)

### 轨迹控制

运行8字轨迹：
```bash
python scripts/franka_trajectory.py --trajectory_type figure8
```

运行椭圆轨迹：
```bash
python scripts/franka_trajectory.py --trajectory_type ellipse
```

参数说明：
- `--trajectory_type`: 轨迹类型 (`figure8` 或 `ellipse`)
- `--trajectory_duration`: 完成一次轨迹的时间(秒)，默认3.0
- `--trajectory_center`: 轨迹中心点 (X Y Z)，默认 `[0.4, 0.0, 0.35]`
- `--trajectory_amplitude`: 轨迹幅值 (X Y Z)，默认 `[0.12, 0.18, 0.0]`

### 自定义轨迹参数

```bash
python scripts/franka_trajectory.py \
    --trajectory_type ellipse \
    --trajectory_duration 5.0 \
    --trajectory_center 0.4 0.0 0.35 \
    --trajectory_amplitude 0.15 0.2 0.0
```

## 技术实现

### 框架说明

本项目基于 IsaacLab 的 Manager-based 管理器框架，继承了官方扩展模板结构。

核心组件：
- 使用 IsaacLab 内置的微分逆运动学控制器 (Differential IK) 处理末端位姿到关节位置的转换
- 使用 IsaacLab 官方提供的 Franka Panda 机器人配置 (`FRANKA_PANDA_HIGH_PD_CFG`)

### 控制架构

1. **位姿控制模式**: 使用 `FrankaPoseEnvCfg` 配置
   - 末端执行器: `panda_hand`
   - IK方法: 阻尼最小二乘法 (DLS)
   - 阻尼系数: 0.05

2. **动作格式**: `[x, y, z, qw, qx, qy, qz]`
   - 位置: 3D笛卡尔坐标 (米)
   - 姿态: 四元数 (qw, qx, qy, qz)

3. **欧拉角转换**: ZYX顺序
   - Roll (绕X轴): 3.14 = 末端朝下
   - Pitch (绕Y轴): 0
   - Yaw (绕Z轴): 0

### 轨迹生成

- **8字轨迹**: Lemniscate of Bernoulli
  ```
  x = center_x + amplitude_x * sin(t)
  y = center_y + amplitude_y * sin(t) * cos(t)
  ```

- **椭圆轨迹**:
  ```
  x = center_x + amplitude_x * cos(t)
  y = center_y + amplitude_y * sin(t)
  ```

## 开发

### 代码格式化

使用 pre-commit 格式化代码：
```bash
pip install pre-commit
pre-commit run --all-files
```

### 扩展为 Omniverse UI 扩展

项目包含 `ui_extension_example.py`，可作为 Omniverse UI 扩展模板。

