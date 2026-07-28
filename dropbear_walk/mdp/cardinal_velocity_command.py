# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Velocity command term with an optional balanced cardinal sampler."""
from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand

from .commands import UniformLevelVelocityCommandCfg


class CardinalVelocityCommand(UniformVelocityCommand):
    """Uniform velocity commands with an exact four-direction training mode.

    When ``cardinal_commands`` is enabled, each environment receives one of
    ``(+x, -x, +y, -y)`` with equal probability.  The non-zero magnitudes are
    taken directly from the configured range extrema, so a range of
    ``x=(-0.2, 0.3), y=(-0.2, 0.2)`` produces the intended commands
    ``forward=0.3``, ``backward=-0.2``, ``left=0.2``, and ``right=-0.2``.
    """

    cfg: UniformLevelVelocityCommandCfg

    def _resample_command(self, env_ids: Sequence[int]):
        if not self.cfg.cardinal_commands:
            super()._resample_command(env_ids)
            return

        env_ids_tensor = torch.as_tensor(
            env_ids, dtype=torch.long, device=self.device
        )
        if env_ids_tensor.numel() == 0:
            return

        x_low, x_high = self.cfg.ranges.lin_vel_x
        y_low, y_high = self.cfg.ranges.lin_vel_y
        cardinal_speeds = torch.tensor(
            [
                (max(0.0, x_high), 0.0),
                (min(0.0, x_low), 0.0),
                (0.0, max(0.0, y_high)),
                (0.0, min(0.0, y_low)),
            ],
            dtype=self.vel_command_b.dtype,
            device=self.device,
        )
        if torch.any(torch.linalg.vector_norm(cardinal_speeds, dim=1) <= 0.0):
            raise ValueError(
                "Cardinal velocity sampling requires non-zero positive and "
                "negative extrema on both planar command axes."
            )

        if self.cfg.cardinal_by_env:
            modes = torch.remainder(
                env_ids_tensor, cardinal_speeds.shape[0]
            )
        else:
            probabilities = torch.as_tensor(
                self.cfg.cardinal_probabilities,
                dtype=self.vel_command_b.dtype,
                device=self.device,
            )
            if (
                probabilities.shape != (4,)
                or torch.any(probabilities < 0.0)
                or torch.sum(probabilities) <= 0.0
            ):
                raise ValueError(
                    "Cardinal probabilities must contain four non-negative "
                    "weights with a positive sum."
                )
            modes = torch.multinomial(
                probabilities,
                num_samples=env_ids_tensor.numel(),
                replacement=True,
            )
        self.vel_command_b[env_ids_tensor, :2] = cardinal_speeds[modes]
        self.vel_command_b[env_ids_tensor, 2] = 0.0
        self.is_heading_env[env_ids_tensor] = False
        self.is_standing_env[env_ids_tensor] = False
