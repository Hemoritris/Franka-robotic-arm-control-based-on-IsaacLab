# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utilities for visual-only target markers in IsaacLab scripts."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg


def make_red_sphere_markers(prim_path: str, radius: float = 0.025) -> VisualizationMarkers:
    """Create red visual-only sphere markers."""
    marker_cfg = VisualizationMarkersCfg(
        prim_path=prim_path,
        markers={
            "sphere": sim_utils.SphereCfg(
                radius=radius,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            ),
        },
    )
    return VisualizationMarkers(marker_cfg)


def env_local_positions_to_world(
    positions: torch.Tensor | list[list[float]] | list[float],
    env,
    visualize_all_envs: bool = False,
) -> torch.Tensor:
    """Convert env-local XYZ positions to world-frame marker positions."""
    env_origins = env.unwrapped.scene.env_origins
    positions = torch.as_tensor(positions, dtype=torch.float32, device=env_origins.device)
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)

    if visualize_all_envs:
        return (positions.unsqueeze(0) + env_origins.unsqueeze(1)).reshape(-1, 3)

    return positions + env_origins[0:1]
