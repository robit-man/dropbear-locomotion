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
        if self.cfg.directional_obstacle_commands:
            self._resample_directional_obstacle_command(env_ids)
            return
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

    def _terrain_label_by_type(self) -> dict[int, str]:
        terrain = self._env.scene.terrain
        if terrain is None or terrain.cfg.terrain_generator is None:
            return {}
        generator = terrain.cfg.terrain_generator
        names = list(generator.sub_terrains)
        proportions = torch.tensor(
            [
                float(generator.sub_terrains[name].proportion)
                for name in names
            ],
            device=self.device,
        )
        proportions /= torch.sum(proportions)
        cumulative = torch.cumsum(proportions, dim=0)
        labels: dict[int, str] = {}
        for terrain_type in range(int(generator.num_cols)):
            fraction = (terrain_type + 0.001) / int(generator.num_cols)
            index = int(
                torch.nonzero(fraction < cumulative, as_tuple=False)[0, 0]
            )
            labels[terrain_type] = names[index]
        return labels

    def _resample_directional_obstacle_command(
        self,
        env_ids: Sequence[int],
    ) -> None:
        """Pair each directional terrain tile with an approach command."""
        env_ids_tensor = torch.as_tensor(
            env_ids,
            dtype=torch.long,
            device=self.device,
        )
        if env_ids_tensor.numel() == 0:
            return
        speed = float(self.cfg.directional_obstacle_speed)
        turn_rate = float(self.cfg.directional_turn_yaw_rate)
        if speed <= 0.0 or turn_rate <= 0.0:
            raise ValueError(
                "Directional obstacle speed and turn yaw rate must be positive"
            )
        mode_commands = {
            "forward_box": (speed, 0.0, 0.0),
            "backward_box": (-speed, 0.0, 0.0),
            "left_box": (0.0, speed, 0.0),
            "right_box": (0.0, -speed, 0.0),
            "turn_left_box": (speed, 0.0, turn_rate),
            "turn_right_box": (speed, 0.0, -turn_rate),
        }
        flat_commands = torch.tensor(
            list(mode_commands.values()),
            dtype=self.vel_command_b.dtype,
            device=self.device,
        )
        terrain = self._env.scene.terrain
        label_by_type = self._terrain_label_by_type()
        if (
            terrain is None
            or not hasattr(terrain, "terrain_types")
            or not label_by_type
        ):
            modes = torch.randint(
                0,
                flat_commands.shape[0],
                (env_ids_tensor.numel(),),
                device=self.device,
            )
            self.vel_command_b[env_ids_tensor, :3] = flat_commands[modes]
        else:
            terrain_types = terrain.terrain_types[env_ids_tensor]
            for local_index, (env_id, terrain_type) in enumerate(
                zip(env_ids_tensor, terrain_types, strict=True)
            ):
                label = label_by_type[int(terrain_type)]
                if label == "flat":
                    # Deterministic by environment keeps all six flat-ground
                    # retention modes represented in every rollout.
                    mode = int(env_id) % int(flat_commands.shape[0])
                    command = flat_commands[mode]
                else:
                    command = torch.tensor(
                        mode_commands[label],
                        dtype=self.vel_command_b.dtype,
                        device=self.device,
                    )
                self.vel_command_b[env_id, :3] = command
        self.is_heading_env[env_ids_tensor] = False
        self.is_standing_env[env_ids_tensor] = False
