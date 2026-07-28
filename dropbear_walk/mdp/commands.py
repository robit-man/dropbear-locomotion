# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Dropbear velocity-command configurations.

The level-based configuration extends the stock ``UniformVelocityCommandCfg``
with a ``limit_ranges`` ceiling that the curriculum term
``lin_vel_cmd_levels`` anneals the current ranges toward.  The runtime command
term can additionally sample the four exact planar cardinal commands.  This
keeps forward, backward, left, and right equally represented during a
multi-direction fine-tune instead of mostly training arbitrary diagonals.
"""
from __future__ import annotations

from dataclasses import MISSING

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    """`UniformVelocityCommandCfg` + an additional `limit_ranges` field.

    - `ranges` (inherited): the CURRENT sampled command range. Starts narrow.
    - `limit_ranges`: the UPPER BOUND the curriculum can push `ranges` toward.
    """

    class_type: str = "{DIR}.cardinal_velocity_command:CardinalVelocityCommand"

    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING

    cardinal_commands: bool = False
    """Sample exact +x, -x, +y, and -y commands with equal probability."""

    cardinal_by_env: bool = False
    """Assign cardinal mode deterministically from the environment index."""

    cardinal_probabilities: tuple[float, float, float, float] = (
        1.0,
        1.0,
        1.0,
        1.0,
    )
    """Relative sampling weights for forward, backward, left, and right."""

    directional_obstacle_commands: bool = False
    """Pair commands with directional obstacle tiles by terrain type."""

    directional_obstacle_speed: float = 0.20
    """Planar speed used by directional obstacle command modes."""

    directional_turn_yaw_rate: float = 0.20
    """Signed yaw magnitude for turn-left/right obstacle approaches."""
