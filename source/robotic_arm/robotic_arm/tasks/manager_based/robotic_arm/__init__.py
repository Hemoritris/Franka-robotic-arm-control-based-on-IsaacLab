# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents
from .robotic_arm_env_cfg import (
    FrankaPointEnvCfg,
    FrankaPoseEnvCfg,
)

##
# Register Gym environments.
##


# Register Franka Joint Position Control environment
gym.register(
    id="Isaac-Lab-robotic_arm-Franka-Point-Control-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robotic_arm_env_cfg:FrankaPointEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Register Franka Differential IK Pose Control environment
gym.register(
    id="Isaac-Lab-robotic_arm-Franka-Pose-Control-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.robotic_arm_env_cfg:FrankaPoseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)