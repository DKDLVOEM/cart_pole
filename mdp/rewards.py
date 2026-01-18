# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def joint_pos_command_target_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize joint position deviation from a command target."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # fetch command target
    target = env.command_manager.get_command(command_name)
    target = wrap_to_pi(target)
    # compute wrapped error
    angle_error = wrap_to_pi(joint_pos - target)
    return torch.sum(torch.square(angle_error), dim=1)


def sine_joint_pos_target(
    env: ManagerBasedRLEnv,
    amplitude: float,
    frequency: float,
    phase: float = 0.0,
    offset: float = 0.0,
) -> torch.Tensor:
    """Compute a sine-wave joint position target for the current episode time."""
    time_s = env.episode_length_buf * env.step_dt
    target = offset + amplitude * torch.sin(2.0 * math.pi * frequency * time_s + phase)
    return wrap_to_pi(target).unsqueeze(1)


def joint_pos_sine_target_l2(
    env: ManagerBasedRLEnv,
    amplitude: float,
    frequency: float,
    phase: float,
    offset: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize joint position deviation from a sine-wave target."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute time-varying target
    target = sine_joint_pos_target(env, amplitude, frequency, phase, offset)
    # compute wrapped angle error
    angle_error = wrap_to_pi(joint_pos - target)
    return torch.sum(torch.square(angle_error), dim=1)


def sine_joint_vel_target(
    env: ManagerBasedRLEnv,
    amplitude: float,
    frequency: float,
    phase: float = 0.0,
) -> torch.Tensor:
    """Compute a sine-wave joint velocity target for the current episode time."""
    time_s = env.episode_length_buf * env.step_dt
    target_vel = 2.0 * math.pi * frequency * amplitude * torch.cos(2.0 * math.pi * frequency * time_s + phase)
    return target_vel.unsqueeze(1)


def joint_vel_sine_target_l2(
    env: ManagerBasedRLEnv,
    amplitude: float,
    frequency: float,
    phase: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize joint velocity deviation from a sine-wave target."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # joint velocities
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    # compute time-varying target velocity
    target_vel = sine_joint_vel_target(env, amplitude, frequency, phase)
    return torch.sum(torch.square(joint_vel - target_vel), dim=1)
