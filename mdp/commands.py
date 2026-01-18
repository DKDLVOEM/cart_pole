# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from .commands_cfg import SinePoleCommandCfg


class SinePoleCommand(CommandTerm):
    """Generate a sine-wave target for the cartpole joint and track position error."""

    cfg: SinePoleCommandCfg

    def __init__(self, cfg: SinePoleCommandCfg, env):
        super().__init__(cfg, env)
        # resolve joint indices
        self._asset: Articulation = self._env.scene[self.cfg.asset_name]
        self._joint_ids, _ = self._asset.find_joints(self.cfg.joint_names, preserve_order=True)
        # command buffer
        self._command = torch.zeros(self.num_envs, len(self._joint_ids), device=self.device)
        # metrics buffers
        self._pos_error_sum = torch.zeros(self.num_envs, device=self.device)
        self._pos_error_steps = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def reset(self, env_ids=None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        # compute mean error per env, then average across envs
        denom = torch.clamp(self._pos_error_steps[env_ids], min=1.0)
        mean_error = self._pos_error_sum[env_ids] / denom
        extras = {"pos_error": torch.mean(mean_error).item()}
        # reset metrics
        self._pos_error_sum[env_ids] = 0.0
        self._pos_error_steps[env_ids] = 0.0
        # reset command counter and resampling
        self.command_counter[env_ids] = 0
        self._resample(env_ids)
        return extras

    def _update_metrics(self):
        joint_pos = wrap_to_pi(self._asset.data.joint_pos[:, self._joint_ids])
        target = self._compute_target()
        angle_error = wrap_to_pi(joint_pos - target)
        self._pos_error_sum += torch.mean(torch.abs(angle_error), dim=1)
        self._pos_error_steps += 1.0

    def _resample_command(self, env_ids):
        # no-op; command is time-based
        pass

    def _update_command(self):
        self._command[:] = self._compute_target()

    def _compute_target(self) -> torch.Tensor:
        time_s = self._env.episode_length_buf * self._env.step_dt
        target = self.cfg.offset + self.cfg.amplitude * torch.sin(
            2.0 * math.pi * self.cfg.frequency * time_s + self.cfg.phase
        )
        target = wrap_to_pi(target).unsqueeze(1)
        if self._command.shape[1] != 1:
            target = target.repeat(1, self._command.shape[1])
        return target
