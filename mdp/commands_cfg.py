# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
from dataclasses import MISSING

from isaaclab.managers import CommandTermCfg
from isaaclab.utils import configclass

from .commands import SinePoleCommand


@configclass
class SinePoleCommandCfg(CommandTermCfg):
    """Configuration for sine-wave pole target command."""

    class_type: type = SinePoleCommand

    asset_name: str = MISSING
    joint_names: list[str] = MISSING
    amplitude: float = 0.5
    frequency: float = 0.5
    phase: float = 0.0
    offset: float = math.pi

    def __post_init__(self) -> None:
        # avoid resampling; command is time-based
        # self.resampling_time_range = (math.inf, math.inf)
        self.resampling_time_range = (10000000.0, 10000000.0)
